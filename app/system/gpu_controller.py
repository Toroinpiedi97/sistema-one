from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from app.system.optimizer import GpuSnapshot, ResourceOptimizer

logger = logging.getLogger("sysrouter.gpu")

GPU_STATE_FILE_DEFAULT = Path(".runtime/gpu_state.json")
_VALID_GPU_PROFILES = frozenset({"stock", "quiet", "performance"})


def build_cuda_env(base_env: dict[str, str], gpu_index: int = 0) -> dict[str, str]:
    """Isola la dGPU NVIDIA rispetto alla iGPU AMD su HP Omen Max AI."""
    env = dict(base_env)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_index))
    return env


def detect_vram_hogs(
    snap: GpuSnapshot,
    threshold_mb: int = 250,
    exclude_pids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Elenca i processi esterni che occupano almeno `threshold_mb` di VRAM."""
    if not snap.available or not snap.per_pid_vram_mb:
        return []
    excluded = exclude_pids or set()
    hogs: list[dict[str, Any]] = []
    for pid, vram_mb in snap.per_pid_vram_mb.items():
        if pid in excluded or vram_mb < threshold_mb:
            continue
        name = "unknown"
        try:
            name = psutil.Process(pid).name()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        hogs.append({"pid": pid, "name": name, "vram_mb": vram_mb})
    hogs.sort(key=lambda item: item["vram_mb"], reverse=True)
    return hogs


def diagnose_gpu_health(snap: GpuSnapshot, temp_warn_c: int = 85) -> list[str]:
    """Diagnostica throttling termico/power, PCIe degradato o P-state bloccato sotto carico."""
    if not snap.available:
        return []
    warnings: list[str] = []
    reasons_lower = [r.lower() for r in snap.throttle_reasons]
    if snap.temp_c >= temp_warn_c or any("thermal" in r for r in reasons_lower):
        warnings.append(f"THERMAL_THROTTLING (temp={snap.temp_c}C, reasons={snap.throttle_reasons})")
    if any("power" in r or "hw_slowdown" in r for r in reasons_lower):
        warnings.append(f"POWER_THROTTLING (draw={snap.power_draw_w}/{snap.power_limit_w}W, reasons={snap.throttle_reasons})")
    if snap.gpu_util_pct > 20 and ((0 < snap.pcie_gen < 3) or (0 < snap.pcie_width < 8)):
        warnings.append(f"PCIE_DEGRADED (Gen{snap.pcie_gen} x{snap.pcie_width})")
    if snap.gpu_util_pct > 20 and snap.pstate.strip().upper() == "P8":
        warnings.append(f"PSTATE_LOCKED_P8 (util={snap.gpu_util_pct}%)")
    return warnings


class GpuController:
    """Gestore GPU sicuro per RTX 5070 Ti (zero overclock, power-limit VBIOS opt-in e verifica VRAM release)."""

    def __init__(self, query_fn: Callable[[], GpuSnapshot] | None = None) -> None:
        self._query_fn = query_fn or ResourceOptimizer()._query_nvidia_smi

    def snapshot(self) -> GpuSnapshot:
        return self._query_fn()

    def apply_profile(
        self,
        profile: str = "stock",
        state_path: Path = GPU_STATE_FILE_DEFAULT,
        gpu_index: int = 0,
    ) -> dict[str, Any]:
        norm_profile = (profile or "stock").strip().lower()
        if norm_profile not in _VALID_GPU_PROFILES:
            raise ValueError(f"Profilo GPU non valido: {profile!r} (attesi: {sorted(_VALID_GPU_PROFILES)})")

        if norm_profile == "stock":
            return {"profile": "stock", "applied": False, "reason": "stock_readonly"}

        snap = self._query_fn()
        if not snap.available:
            return {"profile": norm_profile, "applied": False, "reason": "nvidia_smi_unavailable"}

        smi = shutil.which("nvidia-smi")
        if not smi:
            return {"profile": norm_profile, "applied": False, "reason": "nvidia_smi_not_found"}

        base_default = snap.power_default_w or snap.power_limit_w
        if base_default <= 0:
            return {"profile": norm_profile, "applied": False, "reason": "power_limit_unsupported"}

        if norm_profile == "quiet":
            raw_target = round(base_default * 0.80)
        else:  # performance (mai overclock, solo limit VBIOS nominale)
            raw_target = round(snap.power_max_w or base_default)

        min_w = snap.power_min_w if snap.power_min_w > 0 else raw_target
        max_w = snap.power_max_w if snap.power_max_w > 0 else raw_target
        target_w = max(min_w, min(max_w, float(raw_target)))
        prev_w = snap.power_limit_w or base_default

        try:
            proc = subprocess.run(
                [smi, "-i", str(gpu_index), "-pl", f"{target_w:.0f}"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
                logger.warning("[GPU] Permessi insufficienti o -pl non supportato (%s); continuo in stock.", detail)
                return {"profile": norm_profile, "applied": False, "reason": f"pl_failed: {detail}"}
        except Exception as exc:
            logger.warning("[GPU] Impossibile impostare power limit (%s); continuo in stock.", exc)
            return {"profile": norm_profile, "applied": False, "reason": f"pl_error: {exc}"}

        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "gpu_index": gpu_index,
            "profile": norm_profile,
            "prev_power_limit_w": round(prev_w, 1),
            "applied_power_limit_w": round(target_w, 1),
        }
        tmp = state_path.with_suffix(state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, state_path)
        return {"profile": norm_profile, "applied": True, "prev_power_limit_w": prev_w, "target_power_limit_w": target_w}

    def restore_profile(self, state_path: Path = GPU_STATE_FILE_DEFAULT) -> dict[str, Any]:
        if not state_path.exists():
            return {"restored": False, "reason": "no_saved_state"}
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            try:
                state_path.unlink()
            except Exception:
                pass
            return {"restored": False, "reason": f"invalid_state: {exc}"}

        prev_w = float(data.get("prev_power_limit_w") or 0.0)
        gpu_index = int(data.get("gpu_index") or 0)
        restored = False
        smi = shutil.which("nvidia-smi")
        if smi and prev_w > 0:
            try:
                proc = subprocess.run(
                    [smi, "-i", str(gpu_index), "-pl", f"{prev_w:.0f}"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                restored = proc.returncode == 0
            except Exception:
                restored = False
        try:
            state_path.unlink()
        except Exception:
            pass
        return {"restored": restored, "prev_power_limit_w": prev_w}

    def wait_vram_released(
        self,
        watched_pids: set[int],
        timeout_s: float = 5.0,
        poll_interval_s: float = 0.25,
    ) -> tuple[bool, int]:
        """Attende che nessuno dei PID osservati trattenga ancora VRAM."""
        if not watched_pids:
            return True, 0
        deadline = time.monotonic() + max(0.0, timeout_s)
        remaining = 0
        while True:
            snap = self._query_fn()
            if not snap.available:
                return True, 0
            remaining = sum(snap.per_pid_vram_mb.get(pid, 0) for pid in watched_pids)
            if remaining == 0:
                return True, 0
            if time.monotonic() >= deadline:
                return False, remaining
            time.sleep(poll_interval_s)
