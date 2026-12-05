"""Helper condiviso per varianti GGUF a file singolo o multi-shard (100% retrocompatibile)."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def resolve_variant_files(variant_cfg: dict[str, Any]) -> list[dict[str, str | None]]:
    """Restituisce la lista ordinata di file/shard [{'filename': str, 'sha256': str | None}] per una variante."""
    raw_files = variant_cfg.get("files")
    primary_name = str(variant_cfg.get("filename") or "").strip()
    primary_sha = (str(variant_cfg.get("sha256") or "").strip().lower()) or None

    if not raw_files:
        if not primary_name:
            raise ValueError("Variante priva di 'filename' o 'files'.")
        return [{"filename": primary_name, "sha256": primary_sha}]

    if not isinstance(raw_files, list):
        raise ValueError("Il campo 'files' della variante deve essere una lista.")

    resolved: list[dict[str, str | None]] = []
    seen: set[str] = set()
    for item in raw_files:
        if isinstance(item, str):
            fname = item.strip()
            sha = None
        elif isinstance(item, dict):
            fname = str(item.get("filename") or "").strip()
            sha = (str(item.get("sha256") or "").strip().lower()) or None
        else:
            raise ValueError(f"Voce 'files' non valida: {item!r}")
        if not fname:
            raise ValueError("Filename vuoto all'interno di 'files'.")
        if fname in seen:
            continue
        seen.add(fname)
        resolved.append({"filename": fname, "sha256": sha})

    if not resolved:
        raise ValueError("Lista 'files' vuota nella variante.")

    if primary_name and resolved[0]["filename"] != primary_name:
        raise ValueError(
            f"Primo shard '{resolved[0]['filename']}' diverso da filename '{primary_name}'."
        )
    if primary_sha and resolved[0]["sha256"] is None:
        resolved[0]["sha256"] = primary_sha
    return resolved


def variant_files_status(
    models_dir: Path,
    variant_cfg: dict[str, Any],
) -> tuple[bool, list[Path], list[str], int]:
    """Verifica se tutti gli shard della variante esistono con size > 0.

    Returns:
        (all_present, present_paths, missing_filenames, total_bytes)
    """
    entries = resolve_variant_files(variant_cfg)
    present_paths: list[Path] = []
    missing_names: list[str] = []
    total_bytes = 0

    for entry in entries:
        fname = str(entry["filename"])
        p = models_dir / fname
        if p.exists() and p.is_file() and p.stat().st_size > 0:
            present_paths.append(p)
            total_bytes += p.stat().st_size
        else:
            missing_names.append(fname)

    return len(missing_names) == 0, present_paths, missing_names, total_bytes
