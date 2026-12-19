from __future__ import annotations

import os
import platform
import re
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import yaml

from app.backends.spec import BackendSpec

if TYPE_CHECKING:
    from app.config import RouterConfig

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_BACKENDS_DIR = _REPO_ROOT / "backends"
_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var_name, default = match.group(1), match.group(2)
            env_val = os.getenv(var_name)
            if env_val is not None:
                return env_val
            return default if default is not None else ""
        return _ENV_VAR_PATTERN.sub(_repl, value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def resolve_backends_dir(raw_dir: str | Path | None = None) -> Path:
    if raw_dir is None:
        return DEFAULT_BACKENDS_DIR
    candidate = Path(raw_dir)
    return candidate if candidate.is_absolute() else (_REPO_ROOT / candidate)


def load_backend_profile_file(profile_path: Path, *, enforce_dir_match: bool = False) -> BackendSpec:
    """Carica e valida un singolo file profile.yaml restituendo un BackendSpec immutabile."""
    if not profile_path.is_file():
        raise FileNotFoundError(f"Profilo backend non trovato: {profile_path}")
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Profilo backend malformato (atteso mapping YAML): {profile_path}")
    expanded = _expand_env(raw)
    spec = BackendSpec.model_validate(expanded)
    if enforce_dir_match and spec.name != profile_path.parent.name:
        raise ValueError(
            f"Mismatch nome backend in {profile_path}: cartella='{profile_path.parent.name}' != name='{spec.name}'"
        )
    return spec.model_copy(update={"profile_dir": profile_path.parent.resolve()})


def discover_backends(backends_dir: Path = DEFAULT_BACKENDS_DIR) -> dict[str, BackendSpec]:
    """Scansiona backends/*/profile.yaml ignorando cartelle con prefisso '_' o '.'."""
    root = resolve_backends_dir(backends_dir)
    if not root.is_dir():
        return {}
    found: dict[str, BackendSpec] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith(("_", ".")):
            continue
        profile_path = entry / "profile.yaml"
        if not profile_path.is_file():
            continue
        spec = load_backend_profile_file(profile_path, enforce_dir_match=True)
        found[spec.name] = spec
    return found


def load_backend_spec(engine_name: str, backends_dir: Path = DEFAULT_BACKENDS_DIR) -> BackendSpec:
    """Carica un backend per nome dalla cartella backends/<engine_name>/profile.yaml."""
    clean = engine_name.strip().lower()
    if not _SLUG_RE.match(clean):
        raise ValueError(f"Nome backend non valido: '{engine_name}'")
    available = discover_backends(backends_dir)
    if clean not in available:
        choices = ", ".join(sorted(available.keys())) or "nessuno"
        raise ValueError(f"Backend '{clean}' non trovato in {resolve_backends_dir(backends_dir)}. Disponibili: {choices}")
    return available[clean]


def resolve_active_backend(
    cfg: RouterConfig,
    *,
    backends_dir: Path | None = None,
) -> BackendSpec | None:
    """Ordine deterministico: SYSROUTER_BACKEND_PROFILE -> SYSROUTER_ENGINE -> cfg.active_backend -> None."""
    explicit_profile = os.getenv("SYSROUTER_BACKEND_PROFILE", "").strip()
    if explicit_profile:
        p = Path(explicit_profile)
        return load_backend_profile_file(p if p.is_absolute() else (_REPO_ROOT / p))

    root = resolve_backends_dir(backends_dir or cfg.backends_dir)
    env_engine = os.getenv("SYSROUTER_ENGINE", "").strip()
    if env_engine:
        return load_backend_spec(env_engine, backends_dir=root)

    if cfg.active_backend:
        return load_backend_spec(cfg.active_backend, backends_dir=root)
    return None


def collect_all_backend_process_names(backends_dir: Path = DEFAULT_BACKENDS_DIR) -> tuple[str, ...]:
    """Raccoglie i nomi processo di tutti i backend scoperti per la hard-guard di AI Focus."""
    names: list[str] = []
    for spec in discover_backends(backends_dir).values():
        for proc in spec.all_process_names:
            if proc not in names:
                names.append(proc)
    return tuple(names)


def _merge_unique(existing: list[str], additions: tuple[str, ...]) -> list[str]:
    merged = list(existing)
    existing_low = {x.strip().lower() for x in merged}
    for item in additions:
        clean = item.strip()
        if clean and clean.lower() not in existing_low:
            merged.append(clean)
            existing_low.add(clean.lower())
    return merged


def _rebase_origin(url: str, origin_of: str) -> str:
    target = urlsplit(origin_of)
    parts = urlsplit(url)
    return urlunsplit((target.scheme, target.netloc, parts.path, parts.query, parts.fragment))


def rebase_backend_endpoints(spec: BackendSpec, effective_base_url: str) -> BackendSpec:
    """Allinea base/health URL dello spec all'endpoint effettivo (override env di host/porta)."""
    if urlsplit(effective_base_url).netloc == urlsplit(spec.base_url).netloc:
        return spec
    fallback = spec.fallback_health_url
    return spec.model_copy(
        update={
            "base_url": effective_base_url,
            "health_url": _rebase_origin(spec.health_url, effective_base_url),
            "fallback_health_url": _rebase_origin(fallback, effective_base_url) if fallback else None,
        }
    )


def apply_backend_to_router_config(
    cfg: RouterConfig,
    spec: BackendSpec,
    *,
    backends_dir: Path | None = None,
) -> RouterConfig:
    """Sincronizza worker_fast e hard-guard/boost optimizer con il BackendSpec attivo."""
    from app.backends.spec import LaunchMode
    from app.schemas import TierName

    worker = cfg.tiers[TierName.WORKER_FAST]
    api_key = os.getenv(spec.api_key_env_var, "").strip() if spec.api_key_env_var else ""
    is_preset_gguf = spec.launch_mode == LaunchMode.PRESET_GGUF
    base_url = (
        os.getenv("BACKEND_BASE_URL", "").strip()
        or (os.getenv("LLAMA_SERVER_URL", "").strip() if is_preset_gguf else "")
        or spec.base_url
    )
    model_id = (
        os.getenv("BACKEND_MODEL_ID", "").strip()
        or (os.getenv("LLAMA_MODEL_NAME", "").strip() if is_preset_gguf else "")
        or spec.model_id
    )

    updated_worker = worker.model_copy(
        update={
            "base_url": base_url,
            "model": model_id,
            "num_ctx": spec.num_ctx,
            "timeout_s": spec.read_timeout_s,
            "is_local": spec.is_local,
            "api_key": api_key or worker.api_key,
        }
    )
    all_procs = collect_all_backend_process_names(resolve_backends_dir(backends_dir or cfg.backends_dir))
    protected = _merge_unique(cfg.optimizer.protected_processes, (*all_procs, *spec.all_process_names))
    boosted = _merge_unique(cfg.optimizer.boost_processes, spec.all_process_names)
    min_ram_mb = max(cfg.optimizer.min_free_ram_mb, int(spec.min_free_ram_gb * 1024))

    updated_opt = cfg.optimizer.model_copy(
        update={
            "protected_processes": protected,
            "boost_processes": boosted,
            "min_free_ram_mb": min_ram_mb,
        }
    )
    new_tiers = dict(cfg.tiers)
    new_tiers[TierName.WORKER_FAST] = updated_worker
    return cfg.model_copy(
        update={
            "active_backend": spec.name,
            "tiers": new_tiers,
            "optimizer": updated_opt,
        }
    )


def resolve_backend_launcher(spec: BackendSpec, *, platform_name: str | None = None) -> Path:
    """Restituisce il percorso dello script di avvio (start.ps1 su Windows, start.sh su POSIX)."""
    if spec.profile_dir is None:
        raise ValueError(f"Backend '{spec.name}' non ha una directory profilo associata.")
    plat = (platform_name or platform.system()).lower()
    script_name = "start.ps1" if plat.startswith("win") else "start.sh"
    launcher = spec.profile_dir / script_name
    if not launcher.is_file():
        raise FileNotFoundError(f"Launcher '{script_name}' mancante per backend '{spec.name}': {launcher}")
    return launcher


def scaffold_backend(
    name: str,
    *,
    backends_dir: Path = DEFAULT_BACKENDS_DIR,
    binary_name: str | None = None,
    model_id: str | None = None,
) -> Path:
    """Genera backends/<name>/ copiando e compilando backends/_template/ con validazione immediata."""
    clean = name.strip().lower()
    if not _SLUG_RE.match(clean):
        raise ValueError(
            f"Nome backend non valido: '{name}'. Usa solo lettere minuscole, cifre, '-' o '_' (max 32 caratteri)."
        )
    root = resolve_backends_dir(backends_dir)
    template_dir = root / "_template"
    if not template_dir.is_dir():
        raise FileNotFoundError(f"Cartella template non trovata: {template_dir}")

    target_dir = (root / clean).resolve()
    if target_dir.parent != root.resolve():
        raise ValueError(f"Path traversal rifiutato per nome backend '{name}'.")
    if target_dir.exists():
        raise FileExistsError(f"Il backend '{clean}' esiste già in {target_dir}")

    env_prefix = re.sub(r"[^A-Z0-9]+", "_", clean.upper()).strip("_") or "CUSTOM"
    replacements = {
        "__ENGINE_NAME__": clean,
        "__DISPLAY_NAME__": clean.replace("-", " ").replace("_", " ").title(),
        "__BINARY_NAME__": (binary_name or clean).strip(),
        "__ENV_PREFIX__": env_prefix,
        "__MODEL_ID__": (model_id or "qwen4-35b-a3b").strip(),
    }

    target_dir.mkdir(parents=True, exist_ok=False)
    for src in sorted(template_dir.iterdir()):
        if not src.is_file():
            continue
        content = src.read_text(encoding="utf-8")
        for token, val in replacements.items():
            content = content.replace(token, val)
        dst = target_dir / src.name
        dst.write_text(content, encoding="utf-8")
        if dst.suffix == ".sh" and os.name != "nt":
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    load_backend_profile_file(target_dir / "profile.yaml", enforce_dir_match=True)
    return target_dir
