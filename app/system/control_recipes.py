from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil

from app.backends.registry import discover_backends
from app.backends.spec import LaunchMode
from app.config import ConfigManager
from app.security import resolve_admin_token
from app.system.backend_preflight import resolve_backend_binary
from app.system.diagnostics import _RUNTIME_ARTIFACTS, _is_pid_alive, _is_port_free, _load_preset
from app.system.model_fit import estimate_model_fit
from app.system.model_shards import resolve_variant_files, variant_files_status
from app.system.optimizer import ResourceOptimizer
from app.system.win_runtime import get_windows_commit_status

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PRESET = _REPO_ROOT / "profiles" / "models" / "qwen4_35b_a3b.yaml"

# Guardrail hardware 32 GiB RAM: q5_k_m (43.2 GB) esclusa dalle scelte guidate 1-click per prevenire OOM/swap
ALLOWED_GUIDED_VARIANTS: tuple[str, ...] = ("iq4_xs", "q4_k_m", "base_iq4_xs")


@dataclass(frozen=True)
class RecipeStep:
    label: str
    script: str  # "engine" | "setup"
    args: tuple[str, ...]


@dataclass(frozen=True)
class Recipe:
    id: str
    section: str  # "now" | "verify" | "model" | "status"
    title: str
    description: str
    recommended_when: str  # "stopped" | "running" | "missing_model" | "never"
    requires_engine: str  # "stopped" | "running" | "any"
    steps: tuple[RecipeStep, ...]
    confirm_message: str | None = None


def _resolve_models_dir(preset: dict[str, Any], models_dir_override: Path | None = None) -> Path:
    if models_dir_override is not None:
        return Path(models_dir_override)
    raw = Path(str(preset.get("models_dir", "models/gguf")))
    return raw if raw.is_absolute() else (_REPO_ROOT / raw)


def _resolve_router_config_path(preset: dict[str, Any]) -> Path:
    raw = Path(str(preset.get("router_config", "profiles/config.omen_qwen4.yaml")))
    return raw if raw.is_absolute() else (_REPO_ROOT / raw)


def list_available_engines_state() -> list[dict[str, Any]]:
    """Restituisce l'elenco dinamico dei motori scoperti in backends/ per Control Center."""
    out: list[dict[str, Any]] = []
    for name, spec in discover_backends().items():
        bin_path = resolve_backend_binary(spec)
        out.append(
            {
                "name": name,
                "display_name": spec.label,
                "description": spec.description,
                "launch_mode": spec.launch_mode.value,
                "binary_name": spec.binary_name,
                "binary_found": bool(bin_path),
                "host": spec.host,
                "port": spec.port,
                "model_env_var": spec.model_env_var,
                "min_free_ram_gb": spec.min_free_ram_gb,
                "min_free_vram_gb": spec.min_free_vram_gb,
                "reasoning_mode": spec.reasoning.mode.value,
            }
        )
    return out


def detect_installed_variants(
    preset_path: Path = DEFAULT_PRESET,
    *,
    models_dir_override: Path | None = None,
) -> dict[str, Any]:
    preset = _load_preset(preset_path)
    models_dir = _resolve_models_dir(preset, models_dir_override=models_dir_override)
    variants_map = preset.get("variants") or {}
    default_variant = str(preset.get("default_variant") or "iq4_xs")

    variants_list: list[dict[str, Any]] = []
    installed_variants: list[str] = []

    for name, info in variants_map.items():
        if not isinstance(info, dict):
            continue
        try:
            shard_entries = resolve_variant_files(info)
            exists, _present_paths, missing_shards, total_bytes = variant_files_status(models_dir, info)
            filename = str(shard_entries[0]["filename"])
            shard_count = len(shard_entries)
        except Exception:
            filename = str(info.get("filename") or "")
            exists = False
            missing_shards = [filename] if filename else []
            total_bytes = 0
            shard_count = 1
        size_gb = round(total_bytes / (1024**3), 2) if total_bytes > 0 else 0.0
        if exists:
            installed_variants.append(str(name))
        variants_list.append(
            {
                "name": str(name),
                "filename": filename,
                "shard_count": shard_count,
                "missing_shards": missing_shards,
                "expected_size_gb": float(info.get("expected_size_gb", 0.0) or 0.0),
                "installed": exists,
                "actual_size_gb": size_gb,
                "guided_allowed": str(name) in ALLOWED_GUIDED_VARIANTS,
            }
        )

    if default_variant in installed_variants:
        active_variant = default_variant
    elif len(installed_variants) == 1:
        active_variant = installed_variants[0]
    elif installed_variants:
        preferred = next((v for v in ALLOWED_GUIDED_VARIANTS if v in installed_variants), None)
        active_variant = preferred or installed_variants[0]
    else:
        active_variant = default_variant if default_variant in variants_map else (
            next(iter(variants_map.keys()), "iq4_xs")
        )

    return {
        "models_dir": str(models_dir),
        "default_variant": default_variant,
        "active_variant": active_variant,
        "active_variant_installed": active_variant in installed_variants,
        "installed_variants": installed_variants,
        "variants": variants_list,
    }


def _fetch_live_telemetry(router_base_url: str, rt_dir: Path) -> dict[str, Any] | None:
    """Legge /v1/admin/live-telemetry lato server (il token admin non viene mai esposto al browser)."""
    token = resolve_admin_token(token_file=rt_dir / "admin.token")
    if not token:
        return None
    try:
        resp = httpx.get(
            f"{router_base_url.rstrip('/')}/v1/admin/live-telemetry",
            params={"limit": 8},
            headers={"Authorization": f"Bearer {token}"},
            timeout=0.8,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def set_router_thinking_mode(
    router_base_url: str,
    rt_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Imposta a caldo la modalità thinking (auto | on | off) sul router usando il token admin locale."""
    clean_mode = str(mode or "").strip().lower()
    if clean_mode not in {"auto", "on", "off"}:
        raise ValueError(f"Modalità thinking non valida: '{mode}' (usa auto | on | off)")
    token = resolve_admin_token(token_file=rt_dir / "admin.token")
    if not token:
        raise RuntimeError("Token admin non trovato (.runtime/admin.token). Verifica che il motore sia avviato.")
    resp = httpx.post(
        f"{router_base_url.rstrip('/')}/v1/admin/thinking",
        json={"mode": clean_mode},
        headers={"Authorization": f"Bearer {token}"},
        timeout=2.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Errore router HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    return data if isinstance(data, dict) else {"mode": clean_mode}


def get_system_state(
    preset_path: Path = DEFAULT_PRESET,
    *,
    runtime_dir: Path | None = None,
    models_dir_override: Path | None = None,
    commit_reader: Any | None = None,
    selected_engine: str | None = None,
) -> dict[str, Any]:
    preset = _load_preset(preset_path)
    rt_dir = runtime_dir or Path(os.getenv("SYSROUTER_RUNTIME_DIR") or str(_REPO_ROOT / ".runtime"))

    router_cfg_path = _resolve_router_config_path(preset)
    if router_cfg_path.exists():
        router_cfg = ConfigManager(router_cfg_path).current
        router_host = str(router_cfg.host or "127.0.0.1")
        router_port = int(router_cfg.port or 4000)
        virtual_model = str(router_cfg.virtual_model_name or "sysrouter/auto")
        default_engine = str(router_cfg.active_backend or "llamacpp")
    else:
        router_host = "127.0.0.1"
        router_port = 4000
        virtual_model = "sysrouter/auto"
        default_engine = "llamacpp"

    llama_host = str(preset.get("llama_host", "127.0.0.1"))
    llama_port = int(preset.get("llama_port", 8081))

    pid_data: dict[str, Any] = {}
    pid_file = rt_dir / "engine.pid"
    if pid_file.exists():
        try:
            loaded = json.loads(pid_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                pid_data = loaded
        except Exception:
            pid_data = {}

    sup_alive = _is_pid_alive(pid_data.get("supervisor_pid"), pid_data.get("supervisor_create_time"))
    router_alive = _is_pid_alive(pid_data.get("router_pid"), pid_data.get("router_create_time"))
    llama_alive = _is_pid_alive(pid_data.get("llama_pid"), pid_data.get("llama_create_time"))
    pid_alive = sup_alive or router_alive or llama_alive

    router_port_busy = not _is_port_free(router_host, router_port)
    engine_running = pid_alive or router_port_busy

    available_engines = list_available_engines_state()
    engine_names = {e["name"] for e in available_engines}
    running_engine = str(pid_data.get("engine") or "").strip() if engine_running else ""
    active_engine = (
        running_engine
        if running_engine in engine_names
        else (selected_engine if selected_engine in engine_names else (default_engine if default_engine in engine_names else "llamacpp"))
    )
    active_engine_meta = next((e for e in available_engines if e["name"] == active_engine), None)
    active_launch_mode = str(active_engine_meta["launch_mode"]) if active_engine_meta else LaunchMode.PRESET_GGUF.value
    if active_engine_meta is not None:
        llama_host = str(active_engine_meta.get("host") or llama_host)
        llama_port = int(active_engine_meta.get("port") or llama_port)
    llama_port_busy = not _is_port_free(llama_host, llama_port)

    vm = psutil.virtual_memory()
    ram_free_gib = round(vm.available / (1024**3), 2)
    ram_total_gib = round(vm.total / (1024**3), 2)

    gpu_info: dict[str, Any] | None = None
    vram_free_gib: float | None = None
    try:
        gpu = ResourceOptimizer()._query_nvidia_smi()
        if gpu is not None and getattr(gpu, "available", False):
            vram_free_gib = gpu.vram_free_mb / 1024.0
            gpu_info = {
                "name": gpu.name,
                "temp_c": gpu.temp_c,
                "vram_used_mib": gpu.vram_used_mb,
                "vram_free_mib": gpu.vram_free_mb,
                "vram_total_mib": gpu.vram_total_mb,
                "power_draw_w": gpu.power_draw_w,
                "power_limit_w": gpu.power_limit_w,
                "pstate": gpu.pstate,
            }
    except Exception:
        gpu_info = None

    commit_info = get_windows_commit_status(raw_reader=commit_reader)
    commit_avail_gib = commit_info["commit_avail_gib"] if commit_info is not None else None

    on_battery: bool | None = None
    try:
        batt = psutil.sensors_battery()
        if batt is not None and batt.power_plugged is not None:
            on_battery = not bool(batt.power_plugged)
    except Exception:
        on_battery = None

    model_info = detect_installed_variants(preset_path, models_dir_override=models_dir_override)
    for var_row in model_info["variants"]:
        var_row["fit"] = estimate_model_fit(
            preset,
            str(var_row["name"]),
            vram_free_gib=vram_free_gib,
            ram_free_gib=ram_free_gib,
            commit_avail_gib=commit_avail_gib,
        )
    active_fit = estimate_model_fit(
        preset,
        str(model_info["active_variant"]),
        vram_free_gib=vram_free_gib,
        ram_free_gib=ram_free_gib,
        commit_avail_gib=commit_avail_gib,
    )
    runtime_artifacts = [name for name in _RUNTIME_ARTIFACTS if (rt_dir / name).exists()]

    if active_launch_mode == LaunchMode.PRESET_GGUF.value and not model_info["active_variant_installed"]:
        suggested_recipe_id = "model_iq4_xs"
    elif engine_running:
        suggested_recipe_id = "verify_quick"
    else:
        suggested_recipe_id = "start_coding"

    router_base_url = f"http://{router_host}:{router_port}"
    live_telemetry = _fetch_live_telemetry(router_base_url, rt_dir) if engine_running else None
    return {
        "preset_path": str(preset_path),
        "preset_name": str(preset.get("name", "qwen4-35b-a3b")),
        "active_engine": active_engine,
        "active_engine_launch_mode": active_launch_mode,
        "available_engines": available_engines,
        "runtime_dir": str(rt_dir),
        "runtime_artifacts_present": runtime_artifacts,
        "engine_running": engine_running,
        "pid_alive": pid_alive,
        "router_port_busy": router_port_busy,
        "llama_port_busy": llama_port_busy,
        "router_base_url": router_base_url,
        "engine_url": f"{router_base_url}/v1",
        "llama_url": f"http://{llama_host}:{llama_port}/v1",
        "model_name": virtual_model,
        "ram_free_gib": ram_free_gib,
        "ram_total_gib": ram_total_gib,
        "gpu": gpu_info,
        "commit": commit_info,
        "model_fit": active_fit,
        "live_telemetry": live_telemetry,
        "on_battery": on_battery,
        "suggested_recipe_id": suggested_recipe_id,
        **model_info,
    }


def build_recipes(
    preset_path: Path = DEFAULT_PRESET,
    *,
    active_variant: str | None = None,
    active_engine: str | None = None,
    launch_mode: str = "preset_gguf",
    router_base_url: str = "http://127.0.0.1:4000",
    virtual_model: str = "sysrouter/auto",
    models_dir_override: Path | None = None,
) -> list[Recipe]:
    preset_str = str(preset_path)
    variant = active_variant
    if not variant:
        variant = detect_installed_variants(preset_path, models_dir_override=models_dir_override)["active_variant"]

    engine_name = (active_engine or "llamacpp").strip() or "llamacpp"
    eng_preset: list[str] = ["--engine", engine_name, "--preset", preset_str]
    eng_global: list[str] = ["--engine", engine_name, "--preset", preset_str, "--variant", variant]
    setup_preset: list[str] = ["--preset", preset_str]
    if models_dir_override is not None:
        m_str = str(models_dir_override)
        eng_preset.extend(["--models-dir", m_str])
        eng_global.extend(["--models-dir", m_str])
        setup_preset.extend(["--models-dir", m_str])

    base_url = router_base_url.rstrip("/")
    eng_label = f"{engine_name} · {variant}" if launch_mode == "preset_gguf" else engine_name
    return [
        Recipe(
            id="start_coding",
            section="now",
            title=f"Avvia per Coding quotidiano ({eng_label})",
            description=(
                "Esegue doctor pre-avvio e poi avvia il motore con Focus throttle, "
                "GPU stock, auto-spegnimento 30m idle e stop automatico su batteria."
            ),
            recommended_when="stopped",
            requires_engine="stopped",
            steps=(
                RecipeStep("Controllo pre-volo (doctor)", "engine", (*eng_global, "doctor")),
                RecipeStep(
                    "Avvio motore in background (Coding quotidiano)",
                    "engine",
                    (
                        *eng_global,
                        "up",
                        "--focus",
                        "--focus-mode",
                        "throttle",
                        "--gpu-profile",
                        "stock",
                        "--idle-timeout",
                        "30",
                        "--stop-on-battery",
                    ),
                ),
            ),
        ),
        Recipe(
            id="start_performance",
            section="now",
            title=f"Avvia Massime Prestazioni ({eng_label})",
            description=(
                "Esegue doctor e avvia a piena potenza (Focus suspend, GPU performance, "
                "idle timeout 60m — consigliato con alimentatore collegato)."
            ),
            recommended_when="never",
            requires_engine="stopped",
            steps=(
                RecipeStep("Controllo pre-volo (doctor)", "engine", (*eng_global, "doctor")),
                RecipeStep(
                    "Avvio motore in background (Massime prestazioni)",
                    "engine",
                    (
                        *eng_global,
                        "up",
                        "--focus",
                        "--focus-mode",
                        "suspend",
                        "--gpu-profile",
                        "performance",
                        "--idle-timeout",
                        "60",
                    ),
                ),
            ),
        ),
        Recipe(
            id="start_quiet",
            section="now",
            title=f"Avvia Silenzioso / Ventole Basse ({eng_label})",
            description=(
                "Esegue doctor e avvia con profilo GPU quiet, Focus throttle, "
                "idle timeout 20m e stop su batteria."
            ),
            recommended_when="never",
            requires_engine="stopped",
            steps=(
                RecipeStep("Controllo pre-volo (doctor)", "engine", (*eng_global, "doctor")),
                RecipeStep(
                    "Avvio motore in background (Silenzioso)",
                    "engine",
                    (
                        *eng_global,
                        "up",
                        "--focus",
                        "--focus-mode",
                        "throttle",
                        "--gpu-profile",
                        "quiet",
                        "--idle-timeout",
                        "20",
                        "--stop-on-battery",
                    ),
                ),
            ),
        ),
        Recipe(
            id="stop_and_audit",
            section="now",
            title="Spegni tutto e verifica che sia pulito",
            description=(
                "Arresta backend e router, ripristina AI Focus e GPU, "
                "poi esegue audit (.runtime pulito, zero segreti SQLite e KPI)."
            ),
            recommended_when="running",
            requires_engine="any",
            steps=(
                RecipeStep("Spegnimento motore e ripristino sistema", "engine", (*eng_preset, "down")),
                RecipeStep("Audit post-sessione", "engine", (*eng_preset, "audit")),
            ),
        ),
        Recipe(
            id="doctor_full",
            section="verify",
            title=f"Controllo pre-volo completo ({eng_label})",
            description=(
                "Verifica binario backend, integrità modello, porte libere, "
                ".runtime, RAM/VRAM, GPU e batteria senza avviare il motore."
            ),
            recommended_when="never",
            requires_engine="any",
            steps=(
                RecipeStep(
                    "Controllo pre-volo completo (doctor --verify-sha256)",
                    "engine",
                    (*eng_global, "doctor", "--verify-sha256"),
                ),
            ),
        ),
        Recipe(
            id="verify_quick",
            section="verify",
            title="Test rapido velocità + stabilità (Bench + Soak 10 turni)",
            description=(
                "Esegue benchmark 200/4k/16k via router (:4000) con gate tok/s e cache, "
                "seguito da soak test live su 10 turni (#33743, tool/diff, sidecar, cancel)."
            ),
            recommended_when="running",
            requires_engine="running",
            steps=(
                RecipeStep(
                    "Benchmark rapido via router",
                    "engine",
                    (*eng_preset, "bench", "--url", base_url, "--model", virtual_model, "--runs", "2"),
                ),
                RecipeStep(
                    "Soak test breve (10 turni)",
                    "engine",
                    (*eng_preset, "soak", "--url", base_url, "--model", virtual_model, "--turns", "10"),
                ),
            ),
        ),
        Recipe(
            id="verify_contract",
            section="verify",
            title="Verifica contratto 4-tier + SSE + tool_calls",
            description=(
                "Testa @trivial, @std, worker_think, @deep, streaming SSE senza leakage <think> "
                "e integrità JSON dei tool_calls sul backend attivo."
            ),
            recommended_when="never",
            requires_engine="running",
            steps=(
                RecipeStep(
                    "Verifica contratto backend",
                    "engine",
                    (*eng_preset, "contract", "--url", base_url, "--model", virtual_model),
                ),
            ),
        ),
        Recipe(
            id="soak_full",
            section="verify",
            title="Soak test completo (60 turni + risorse)",
            description="Stress test live su 60 turni verificando tok/s, cache-hit, RAM e temperatura GPU.",
            recommended_when="never",
            requires_engine="running",
            steps=(
                RecipeStep(
                    "Soak test completo (60 turni)",
                    "engine",
                    (*eng_preset, "soak", "--url", base_url, "--model", virtual_model, "--turns", "60"),
                ),
            ),
        ),
        Recipe(
            id="auto_tune",
            section="verify",
            title=f"Auto-Tune tok/s su questo PC ({variant})",
            description=(
                "Confronta la griglia sicura thread/MoE/MTP depth 1 (#33673) a motore fermo "
                "e stampa la configurazione più veloce."
            ),
            recommended_when="never",
            requires_engine="stopped",
            steps=(
                RecipeStep(
                    "Auto-Tune configurazione thread/MoE/MTP",
                    "engine",
                    (*eng_global, "tune", "--runs", "2"),
                ),
            ),
        ),
        Recipe(
            id="model_iq4_xs",
            section="model",
            title="Installa / Verifica modello iq4_xs (Consigliato · 32.3 GB)",
            description=(
                "Quantizzazione consigliata su 32 GB RAM + 12 GB VRAM grazie a mmap pigro "
                "e Engram offload su NVMe."
            ),
            recommended_when="missing_model",
            requires_engine="stopped",
            steps=(
                RecipeStep(
                    "Setup e verifica variante iq4_xs",
                    "setup",
                    (*setup_preset, "--variant", "iq4_xs"),
                ),
            ),
        ),
        Recipe(
            id="model_q4_k_m",
            section="model",
            title="Passa a modello q4_k_m (Qualità alta · 37.4 GB)",
            description=(
                "Scarica Q4_K_M e rimuove la variante GGUF precedente dello stesso preset "
                "(--replace --yes) per risparmiare spazio su SSD."
            ),
            recommended_when="never",
            requires_engine="stopped",
            confirm_message=(
                "Scaricare q4_k_m (37.4 GB) eliminando i file delle altre varianti di questo preset (--replace)?"
            ),
            steps=(
                RecipeStep(
                    "Download q4_k_m + pulizia variante precedente",
                    "setup",
                    (*setup_preset, "--variant", "q4_k_m", "--replace", "--yes"),
                ),
            ),
        ),
        Recipe(
            id="model_base_iq4_xs",
            section="model",
            title="Passa a modello ufficiale base_iq4_xs (32.3 GB)",
            description=(
                "Scarica la variante ufficiale Qwen4 base IQ4_XS sostituendo la quant precedente su disco."
            ),
            recommended_when="never",
            requires_engine="stopped",
            confirm_message=(
                "Scaricare base_iq4_xs (32.3 GB) eliminando i file delle altre varianti di questo preset (--replace)?"
            ),
            steps=(
                RecipeStep(
                    "Download base_iq4_xs + pulizia variante precedente",
                    "setup",
                    (*setup_preset, "--variant", "base_iq4_xs", "--replace", "--yes"),
                ),
            ),
        ),
        Recipe(
            id="status_detail",
            section="status",
            title="Stato dettagliato processi, GPU, VRAM e RAM",
            description="Stampa lo stato completo del supervisore, GPU RTX 5070 Ti, VRAM e memoria libera.",
            recommended_when="never",
            requires_engine="any",
            steps=(
                RecipeStep("Lettura stato sistema e GPU", "engine", (*eng_global, "status")),
            ),
        ),
    ]


def build_recipes_for_state(
    state: dict[str, Any],
    *,
    preset_path: Path | None = None,
    models_dir_override: Path | None = None,
) -> dict[str, Recipe]:
    resolved_preset = preset_path or Path(str(state.get("preset_path") or DEFAULT_PRESET))
    recipes = build_recipes(
        resolved_preset,
        active_variant=str(state.get("active_variant") or ""),
        active_engine=str(state.get("active_engine") or "llamacpp"),
        launch_mode=str(state.get("active_engine_launch_mode") or "preset_gguf"),
        router_base_url=str(state.get("router_base_url") or "http://127.0.0.1:4000"),
        virtual_model=str(state.get("model_name") or "sysrouter/auto"),
        models_dir_override=models_dir_override,
    )
    return {r.id: r for r in recipes}


def step_to_command(
    step: RecipeStep,
    *,
    repo_root: Path = _REPO_ROOT,
    python_exe: str | None = None,
) -> list[str]:
    script_map = {
        "engine": repo_root / "scripts" / "engine.py",
        "setup": repo_root / "scripts" / "setup_model.py",
    }
    if step.script not in script_map:
        raise ValueError(f"Script non consentito nella whitelist: {step.script}")
    return [python_exe or sys.executable, str(script_map[step.script]), *step.args]


def check_recipe_precondition(recipe: Recipe, state: dict[str, Any]) -> tuple[bool, str | None]:
    running = bool(state.get("engine_running"))
    installed = bool(state.get("active_variant_installed"))
    launch_mode = str(state.get("active_engine_launch_mode") or LaunchMode.PRESET_GGUF.value)

    if recipe.requires_engine == "stopped" and running:
        return False, "Richiede motore fermo (esegui prima 'Spegni tutto')."
    if recipe.requires_engine == "running" and not running:
        return False, "Richiede motore attivo (esegui prima una ricetta di avvio)."
    if recipe.id.startswith("start_") and launch_mode == LaunchMode.PRESET_GGUF.value and not installed:
        return False, f"Modello {state.get('active_variant')} non trovato su disco (esegui prima Setup modello)."
    return True, None


def recipe_to_dict(recipe: Recipe, state: dict[str, Any]) -> dict[str, Any]:
    available, reason = check_recipe_precondition(recipe, state)
    running = bool(state.get("engine_running"))
    installed = bool(state.get("active_variant_installed"))
    launch_mode = str(state.get("active_engine_launch_mode") or LaunchMode.PRESET_GGUF.value)
    ready_to_start = installed or (launch_mode != LaunchMode.PRESET_GGUF.value)
    recommended = False
    if recipe.recommended_when == "missing_model" and not ready_to_start:
        recommended = True
    elif recipe.recommended_when == "stopped" and ready_to_start and not running:
        recommended = True
    elif recipe.recommended_when == "running" and running:
        recommended = True

    return {
        "id": recipe.id,
        "section": recipe.section,
        "title": recipe.title,
        "description": recipe.description,
        "recommended": recommended,
        "available": available,
        "unavailable_reason": reason,
        "requires_engine": recipe.requires_engine,
        "confirm_message": recipe.confirm_message,
        "steps": [
            {
                "label": st.label,
                "script": st.script,
                "args": list(st.args),
            }
            for st in recipe.steps
        ],
    }

