from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

from app.config import OptimizerAction, OptimizerConfig

logger = logging.getLogger("sysrouter.optimizer")

# Hard-coded kernel/system safety net: questi nomi non verranno MAI toccati nemmeno se rimossi da config.yaml
_IMMUTABLE_OS_GUARDS = frozenset(
    {
        "system",
        "system idle process",
        "init",
        "systemd",
        "kernel_task",
        "csrss",
        "wininit",
        "winlogon",
        "services",
        "lsass",
        "smss",
        "svchost",
        "dwm",
        "explorer",
        "sshd",
        "xorg",
        "xwayland",
        "gnome-shell",
        "kwin_wayland",
    }
)


def normalize_proc_name(name: str) -> str:
    """Normalizza nomi Windows/Linux rimuovendo path ed estensione .exe."""
    base = os.path.basename(name.strip()).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


@dataclass
class GpuSnapshot:
    available: bool = False
    name: str = "N/A"
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    gpu_util_pct: int = 0
    temp_c: int = 0
    per_pid_vram_mb: dict[int, int] = field(default_factory=dict)


@dataclass
class ProcessHog:
    pid: int
    name: str
    ram_mb: float
    vram_mb: int
    cpu_pct: float
    protected: bool
    is_llm_target: bool
    is_heavy_background: bool
    is_closable: bool


@dataclass
class SavedProcState:
    pid: int
    name: str
    prev_nice: int | None = None
    was_suspended: bool = False
    create_time: float | None = None


class ResourceOptimizer:
    """
    'AI Focus Mode' cross-platform (Windows 11 + Linux) per HP Omen Max AI:
    - Ispeziona VRAM GPU (nvidia-smi), RAM e CPU (psutil).
    - Identifica app pesanti in background che rubano VRAM/RAM agli LLM.
    - Protegge con hard-guard OS, IDE, terminali e motori LLM (Ollama/Colibri/llama-server/Sistema One).
    - Supporta 3 azioni: throttle (priorità bassa), suspend (reversibile), terminate (solo app chiudibili).
    - Persiste lo stato su disco (.runtime/ai_focus_state.json) con create_time guard per restore cross-processo.
    """

    def __init__(self, state_path: str | Path = ".runtime/ai_focus_state.json") -> None:
        self._is_windows = platform.system().lower() == "windows"
        self._state_path = Path(state_path)
        self._saved_states: dict[int, SavedProcState] = {}

    @property
    def state_path(self) -> Path:
        return self._state_path

    def _save_state_to_disk(self) -> None:
        if not self._saved_states:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "processes": [asdict(s) for s in self._saved_states.values()],
            }
            tmp_path = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, self._state_path)
        except Exception as exc:
            logger.warning("Impossibile salvare stato AI Focus su %s: %s", self._state_path, exc)

    def _load_state_from_disk(self) -> None:
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            for item in raw.get("processes", []):
                pid = int(item["pid"])
                if pid not in self._saved_states:
                    self._saved_states[pid] = SavedProcState(
                        pid=pid,
                        name=str(item.get("name", "")),
                        prev_nice=item.get("prev_nice"),
                        was_suspended=bool(item.get("was_suspended", False)),
                        create_time=item.get("create_time"),
                    )
        except Exception as exc:
            logger.warning("Impossibile leggere stato AI Focus da %s: %s", self._state_path, exc)

    def _clear_state_file(self) -> None:
        try:
            if self._state_path.exists():
                self._state_path.unlink()
        except Exception as exc:
            logger.debug("Impossibile rimuovere %s: %s", self._state_path, exc)

    def _query_nvidia_smi(self) -> GpuSnapshot:
        smi = shutil.which("nvidia-smi")
        if not smi:
            return GpuSnapshot(available=False)

        snap = GpuSnapshot(available=True)
        try:
            gpu_out = subprocess.check_output(
                [
                    smi,
                    "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3.0,
                stderr=subprocess.DEVNULL,
            ).strip()
            if gpu_out:
                first_line = gpu_out.splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 6:
                    snap.name = parts[0]
                    snap.vram_total_mb = _safe_int(parts[1])
                    snap.vram_used_mb = _safe_int(parts[2])
                    snap.vram_free_mb = _safe_int(parts[3])
                    snap.gpu_util_pct = _safe_int(parts[4])
                    snap.temp_c = _safe_int(parts[5])
        except Exception as exc:
            logger.debug("Query GPU nvidia-smi fallita: %s", exc)
            return GpuSnapshot(available=False)

        # Rileva uso VRAM per singolo PID (sia compute che graphics apps su Windows/Linux)
        for query_flag in ("--query-compute-apps=pid,used_gpu_memory", "--query-apps=pid,used_gpu_memory"):
            try:
                app_out = subprocess.check_output(
                    [smi, query_flag, "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3.0,
                    stderr=subprocess.DEVNULL,
                ).strip()
                for line in app_out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        pid = _safe_int(parts[0])
                        mem = _safe_int(parts[1])
                        if pid > 0 and mem > 0:
                            snap.per_pid_vram_mb[pid] = max(snap.per_pid_vram_mb.get(pid, 0), mem)
            except Exception:
                continue

        return snap

    def _is_protected(self, pid: int, norm_name: str, cfg: OptimizerConfig) -> bool:
        if pid in (0, 1, os.getpid(), os.getppid()):
            return True
        if norm_name in _IMMUTABLE_OS_GUARDS:
            return True
        protected_set = {normalize_proc_name(p) for p in cfg.protected_processes}
        return norm_name in protected_set

    def scan_resources(self, cfg: OptimizerConfig, top_n: int = 20) -> dict[str, Any]:
        """Scansiona GPU VRAM, RAM, CPU e classifica i processi più pesanti."""
        gpu = self._query_nvidia_smi()
        vm = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=0.05)

        heavy_set = {normalize_proc_name(p) for p in cfg.heavy_background_apps}
        closable_set = {normalize_proc_name(p) for p in cfg.closable_apps}
        boost_set = {normalize_proc_name(p) for p in cfg.boost_processes}

        hogs: list[ProcessHog] = []
        for proc in psutil.process_iter(attrs=["pid", "name", "memory_info", "cpu_percent"]):
            try:
                info = proc.info
                pid = int(info["pid"])
                raw_name = str(info.get("name") or "")
                norm = normalize_proc_name(raw_name)
                mem_info = info.get("memory_info")
                ram_mb = round((mem_info.rss / (1024 * 1024)), 1) if mem_info else 0.0
                vram_mb = gpu.per_pid_vram_mb.get(pid, 0)
                p_cpu = round(float(info.get("cpu_percent") or 0.0), 1)

                protected = self._is_protected(pid, norm, cfg)
                is_llm = norm in boost_set
                is_heavy = (not protected) and (norm in heavy_set)
                is_closable = (not protected) and (norm in closable_set)

                if vram_mb > 0 or ram_mb >= 120.0 or is_heavy or is_llm:
                    hogs.append(
                        ProcessHog(
                            pid=pid,
                            name=raw_name,
                            ram_mb=ram_mb,
                            vram_mb=vram_mb,
                            cpu_pct=p_cpu,
                            protected=protected,
                            is_llm_target=is_llm,
                            is_heavy_background=is_heavy,
                            is_closable=is_closable,
                        )
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        # Ordina prima per VRAM usata, poi per RAM usata
        hogs.sort(key=lambda h: (h.vram_mb, h.ram_mb), reverse=True)

        reclaimable_targets = [h for h in hogs if h.is_heavy_background]
        vram_warning = gpu.available and gpu.vram_free_mb < cfg.min_free_vram_mb
        ram_free_mb = round(vm.available / (1024 * 1024), 1)
        ram_warning = ram_free_mb < cfg.min_free_ram_mb

        return {
            "platform": platform.system(),
            "gpu": {
                "available": gpu.available,
                "name": gpu.name,
                "vram_total_mb": gpu.vram_total_mb,
                "vram_used_mb": gpu.vram_used_mb,
                "vram_free_mb": gpu.vram_free_mb,
                "gpu_util_pct": gpu.gpu_util_pct,
                "temp_c": gpu.temp_c,
                "below_recommended_free_vram": vram_warning,
            },
            "system": {
                "cpu_percent": cpu_pct,
                "cpu_cores_logical": psutil.cpu_count(logical=True),
                "ram_total_mb": round(vm.total / (1024 * 1024), 1),
                "ram_used_mb": round(vm.used / (1024 * 1024), 1),
                "ram_free_mb": ram_free_mb,
                "below_recommended_free_ram": ram_warning,
            },
            "summary": {
                "reclaimable_processes": len(reclaimable_targets),
                "estimated_reclaimable_vram_mb": sum(h.vram_mb for h in reclaimable_targets),
                "estimated_reclaimable_ram_mb": round(sum(h.ram_mb for h in reclaimable_targets), 1),
                "currently_managed_for_restore": len(self._saved_states),
            },
            "top_processes": [asdict(h) for h in hogs[:top_n]],
        }

    def _low_priority_value(self) -> int:
        if self._is_windows:
            return getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000)
        return 15

    def _high_priority_value(self) -> int:
        if self._is_windows:
            return getattr(psutil, "HIGH_PRIORITY_CLASS", 0x0080)
        return -5

    def _safe_create_time(self, proc: psutil.Process) -> float | None:
        try:
            return float(proc.create_time())
        except Exception:
            return None

    def _apply_low_priority(self, proc: psutil.Process, norm_name: str) -> str:
        prev = proc.nice()
        ctime = self._safe_create_time(proc)
        target = self._low_priority_value()
        proc.nice(target)
        # Su Windows/Linux abbassa anche la priorità I/O se supportato
        if hasattr(proc, "ionice"):
            try:
                if self._is_windows:
                    proc.ionice(getattr(psutil, "IOPRIO_VERYLOW", 0))
                else:
                    proc.ionice(getattr(psutil, "IOPRIO_CLASS_IDLE", 3))
            except Exception:
                pass
        self._saved_states.setdefault(
            proc.pid,
            SavedProcState(pid=proc.pid, name=norm_name, prev_nice=prev, create_time=ctime),
        )
        return "throttled"

    def _apply_high_priority(self, proc: psutil.Process, norm_name: str) -> str:
        prev = proc.nice()
        ctime = self._safe_create_time(proc)
        target = self._high_priority_value()
        proc.nice(target)
        self._saved_states.setdefault(
            proc.pid,
            SavedProcState(pid=proc.pid, name=norm_name, prev_nice=prev, create_time=ctime),
        )
        return "boosted"

    def optimize(
        self,
        cfg: OptimizerConfig,
        *,
        action: OptimizerAction | None = None,
        dry_run: bool = True,
        boost_llms: bool | None = None,
    ) -> dict[str, Any]:
        """
        Esegue AI Focus Mode:
        - `dry_run=True` (default): simula e mostra esattamente cosa verrebbe toccato e quanti MB si liberano.
        - `action=THROTTLE`: abbassa priorità CPU/IO delle app pesanti in background.
        - `action=SUSPEND`: mette in pausa le app pesanti (100% reversibile con `restore()`).
        - `action=TERMINATE`: chiude gentilmente SOLO i processi presenti in `cfg.closable_apps` (mai browser/IDE se non inclusi).
        - `boost_llms=True`: eleva la priorità di Ollama, Colibri, llama-server e Sistema One.
        """
        if cfg.state_file and self._state_path == Path(".runtime/ai_focus_state.json"):
            self._state_path = Path(cfg.state_file)
        chosen_action = action or cfg.default_action
        do_boost = cfg.boost_llm_priority if boost_llms is None else boost_llms

        scan = self.scan_resources(cfg, top_n=100)
        affected: list[dict[str, Any]] = []
        boosted: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for item in scan["top_processes"]:
            pid = int(item["pid"])
            raw_name = str(item["name"])
            norm = normalize_proc_name(raw_name)

            # 1. Boost priorità ai motori LLM utili
            if do_boost and item["is_llm_target"]:
                entry = {"pid": pid, "name": raw_name, "action": "would_boost" if dry_run else "boosted"}
                if not dry_run:
                    try:
                        proc = psutil.Process(pid)
                        self._apply_high_priority(proc, norm)
                    except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                        entry["action"] = f"boost_skipped({type(exc).__name__})"
                boosted.append(entry)
                continue

            # 2. Hard-guard: mai toccare processi protetti
            if item["protected"] or self._is_protected(pid, norm, cfg):
                continue

            if not item["is_heavy_background"]:
                continue

            # In modalità TERMINATE chiude SOLO le app esplicitamente in closable_apps;
            # le altre app pesanti (es. browser aperti) vengono solo throttled per sicurezza!
            effective_action = chosen_action
            if chosen_action == OptimizerAction.TERMINATE and not item["is_closable"]:
                effective_action = OptimizerAction.THROTTLE

            record = {
                "pid": pid,
                "name": raw_name,
                "ram_mb": item["ram_mb"],
                "vram_mb": item["vram_mb"],
                "planned_action": effective_action.value,
                "status": "dry_run" if dry_run else "pending",
            }

            if dry_run:
                affected.append(record)
                continue

            try:
                proc = psutil.Process(pid)
                if effective_action == OptimizerAction.THROTTLE:
                    record["status"] = self._apply_low_priority(proc, norm)
                elif effective_action == OptimizerAction.SUSPEND:
                    prev = proc.nice()
                    ctime = self._safe_create_time(proc)
                    proc.suspend()
                    self._saved_states[pid] = SavedProcState(
                        pid=pid, name=norm, prev_nice=prev, was_suspended=True, create_time=ctime
                    )
                    record["status"] = "suspended"
                elif effective_action == OptimizerAction.TERMINATE:
                    proc.terminate()
                    record["status"] = "terminated"
                affected.append(record)
            except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                record["status"] = f"skipped({type(exc).__name__})"
                skipped.append(record)

        if not dry_run and self._saved_states:
            self._save_state_to_disk()

        return {
            "dry_run": dry_run,
            "requested_action": chosen_action.value,
            "gpu_before": scan["gpu"],
            "system_before": scan["system"],
            "estimated_vram_freed_mb": sum(r["vram_mb"] for r in affected if r["planned_action"] == "terminate"),
            "estimated_ram_freed_mb": round(
                sum(r["ram_mb"] for r in affected if r["planned_action"] == "terminate"), 1
            ),
            "affected_count": len(affected),
            "boosted_count": len(boosted),
            "affected": affected,
            "boosted": boosted,
            "skipped": skipped,
        }

    def restore(self) -> dict[str, Any]:
        """Ripristina tutti i processi sospesi o con priorità modificata da AI Focus Mode (anche cross-processo)."""
        self._load_state_from_disk()
        restored: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []

        for pid, saved in list(self._saved_states.items()):
            try:
                proc = psutil.Process(pid)
                # Guard anti PID-reuse: verifica create_time prima di toccare il processo
                if saved.create_time is not None:
                    actual_ctime = self._safe_create_time(proc)
                    if actual_ctime is not None and abs(actual_ctime - saved.create_time) > 1.0:
                        failed.append({"pid": pid, "name": saved.name, "error": "PidReused"})
                        continue
                if saved.was_suspended:
                    proc.resume()
                if saved.prev_nice is not None:
                    proc.nice(saved.prev_nice)
                restored.append({"pid": pid, "name": saved.name, "was_suspended": saved.was_suspended})
            except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                failed.append({"pid": pid, "name": saved.name, "error": type(exc).__name__})
            finally:
                self._saved_states.pop(pid, None)

        self._clear_state_file()

        return {
            "restored_count": len(restored),
            "failed_count": len(failed),
            "restored": restored,
            "failed": failed,
        }


def _safe_int(val: str) -> int:
    try:
        return int(float(val.strip()))
    except (ValueError, TypeError):
        return 0
