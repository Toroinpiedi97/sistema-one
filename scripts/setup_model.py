#!/usr/bin/env python3
"""
Download verificato (spazio disco + SHA256 esplicito) di modelli GGUF da preset YAML.

Uso:
  python3 scripts/setup_model.py --preset profiles/models/qwen4_35b_a3b.yaml --variant iq4_xs
  python3 scripts/setup_model.py --variant q4_k_m --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.system.model_shards import resolve_variant_files, variant_files_status

DEFAULT_PRESET = _REPO_ROOT / "profiles/models/qwen4_35b_a3b.yaml"


def load_preset(preset_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "variants" not in raw:
        raise ValueError(f"Preset non valido: {preset_path}")
    return raw


def resolve_variant(preset: dict[str, Any], variant_name: str | None) -> tuple[str, dict[str, Any]]:
    chosen = variant_name or str(preset.get("default_variant") or "")
    variants = preset["variants"]
    if chosen not in variants:
        avail = ", ".join(variants.keys())
        raise ValueError(f"Variante '{chosen}' non trovata. Disponibili: {avail}")
    return chosen, dict(variants[chosen])


def check_disk_space(target_dir: Path, required_gb: float, margin_gb: float = 5.0) -> tuple[bool, float]:
    check_path = target_dir
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    free_gb = usage.free / (1000 ** 3)
    needed_gb = required_gb + margin_gb
    return free_gb >= needed_gb, round(free_gb, 2)


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def fetch_hf_expected_sha256(repo_id: str, revision: str, filename: str, timeout_s: float = 15.0) -> str | None:
    """Interroga l'API metadati di HuggingFace per ottenere l'lfs.oid (SHA256) della revisione."""
    url = f"https://huggingface.co/api/models/{repo_id}/revision/{revision}"
    try:
        resp = httpx.get(url, params={"blobs": "true"}, timeout=timeout_s, follow_redirects=True)
        if resp.status_code != 200:
            return None
        data = resp.json()
        for sibling in data.get("siblings", []):
            if sibling.get("rfilename") == filename:
                lfs = sibling.get("lfs") or {}
                oid = lfs.get("oid") or sibling.get("oid")
                if isinstance(oid, str) and len(oid) == 64:
                    return oid.lower()
    except Exception:
        return None
    return None


def find_hf_cli() -> list[str]:
    for binary in ("hf", "huggingface-cli"):
        found = shutil.which(binary)
        if found:
            return [found, "download"]
    raise RuntimeError(
        "CLI HuggingFace (`hf` o `huggingface-cli`) non trovato. "
        "Installa con: pip install -U 'huggingface-hub>=1.0.0'"
    )


def list_variants(
    preset_path: Path,
    models_dir_override: Path | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    preset = load_preset(preset_path)
    models_dir = models_dir_override or (_REPO_ROOT / str(preset.get("models_dir", "models/gguf")))
    default_name = str(preset.get("default_variant") or "")
    rows: list[dict[str, Any]] = []
    for name, raw_var in preset["variants"].items():
        var = dict(raw_var)
        shard_entries = resolve_variant_files(var)
        all_present, present_paths, missing_names, total_bytes = variant_files_status(models_dir, var)
        actual_gb = round(total_bytes / (1000 ** 3), 2) if present_paths else None
        rows.append(
            {
                "variant": name,
                "default": name == default_name,
                "repo_id": str(var["repo_id"]),
                "filename": str(shard_entries[0]["filename"]),
                "shard_count": len(shard_entries),
                "missing_shards": missing_names,
                "expected_size_gb": float(var.get("expected_size_gb", 0.0)),
                "present": all_present,
                "actual_size_gb": actual_gb,
            }
        )
    return models_dir, rows


def _print_variants_table(models_dir: Path, rows: list[dict[str, Any]]) -> None:
    print(f"=== Varianti preset ({models_dir}) ===")
    print(f"{'VARIANTE':14s} | {'ATTESO':>8s} | {'STATO':20s} | {'FILE'}")
    print("-" * 90)
    for r in rows:
        name = f"{r['variant']}*" if r["default"] else r["variant"]
        exp_str = f"{r['expected_size_gb']:.1f} GB"
        if r["present"]:
            stato = f"PRESENTE ({r['actual_size_gb']:.1f} GB)"
        elif r.get("missing_shards") and r.get("actual_size_gb") is not None:
            stato = f"INCOMPLETO ({r['shard_count'] - len(r['missing_shards'])}/{r['shard_count']})"
        else:
            stato = "assente"
        suffix = f" (+{r['shard_count'] - 1} shard)" if r.get("shard_count", 1) > 1 else ""
        print(f"{name:14s} | {exp_str:>8s} | {stato:20s} | {r['filename']}{suffix}")


def find_replaceable_files(
    preset: dict[str, Any],
    keep_variant: str,
    models_dir: Path,
) -> list[Path]:
    keep_filenames = {str(e["filename"]) for e in resolve_variant_files(preset["variants"][keep_variant])}
    seen: set[str] = set()
    targets: list[Path] = []
    for var in preset["variants"].values():
        for entry in resolve_variant_files(var):
            fname = str(entry["filename"])
            if fname in keep_filenames or fname in seen:
                continue
            seen.add(fname)
            candidate = models_dir / fname
            if candidate.is_file():
                targets.append(candidate)
    return targets


def replace_other_preset_variants(
    preset: dict[str, Any],
    keep_variant: str,
    models_dir: Path,
) -> tuple[list[Path], float]:
    """Rimuove solo altri file GGUF dichiarati nello stesso preset, preservando file esterni."""
    removed: list[Path] = []
    freed_gb = 0.0
    for target in find_replaceable_files(preset, keep_variant, models_dir):
        size_gb = target.stat().st_size / (1000 ** 3)
        target.unlink()
        removed.append(target)
        freed_gb += size_gb
    return removed, round(freed_gb, 2)


def download_and_verify(
    preset_path: Path,
    variant_name: str | None = None,
    *,
    models_dir_override: Path | None = None,
    verify_only: bool = False,
    skip_sha256: bool = False,
    include_vision: bool = False,
    replace_others: bool = False,
) -> Path:
    preset = load_preset(preset_path)
    chosen, var = resolve_variant(preset, variant_name)

    models_dir = models_dir_override or (_REPO_ROOT / str(preset.get("models_dir", "models/gguf")))
    models_dir.mkdir(parents=True, exist_ok=True)
    shard_entries = resolve_variant_files(var)
    target_file = models_dir / str(shard_entries[0]["filename"])

    all_present, _present_paths, missing_names, present_bytes = variant_files_status(models_dir, var)
    expected_size_gb = float(var.get("expected_size_gb", 0.0))
    margin_gb = float(preset.get("preflight", {}).get("min_disk_margin_gb", 5.0))

    if not verify_only and not all_present:
        replaceable = find_replaceable_files(preset, chosen, models_dir) if replace_others else []
        reclaimable_gb = sum(p.stat().st_size / (1000 ** 3) for p in replaceable)
        already_on_disk_gb = present_bytes / (1000 ** 3)
        net_required_gb = max(0.0, expected_size_gb - already_on_disk_gb - reclaimable_gb)
        ok_disk, free_gb = check_disk_space(models_dir, net_required_gb, margin_gb)
        if not ok_disk:
            raise RuntimeError(
                f"Spazio disco insufficiente su {models_dir}: liberi {free_gb:.1f} GB "
                f"(+ {reclaimable_gb:.1f} GB recuperabili), "
                f"servono almeno {expected_size_gb + margin_gb:.1f} GB "
                f"({expected_size_gb:.1f} GB file + {margin_gb:.1f} GB margine)."
            )

        hf_cli = find_hf_cli()

        if replace_others:
            removed, freed_gb = replace_other_preset_variants(preset, chosen, models_dir)
            if removed:
                names = ", ".join(p.name for p in removed)
                print(f"[{chosen}] Rimossi {len(removed)} file del preset ({freed_gb:.2f} GB liberati): {names}")

        for idx, fname in enumerate(missing_names, start=1):
            cmd = [
                *hf_cli,
                str(var["repo_id"]),
                fname,
                "--revision",
                str(var.get("revision", "main")),
                "--local-dir",
                str(models_dir),
            ]
            if not include_vision:
                cmd.extend(["--exclude", "*mmproj*"])

            shard_tag = f" ({idx}/{len(missing_names)})" if len(shard_entries) > 1 else ""
            print(f"[{chosen}]{shard_tag} Avvio download: {' '.join(cmd)}")
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Download fallito su {fname} (exit code {proc.returncode})")
    elif replace_others and not verify_only and all_present:
        removed, freed_gb = replace_other_preset_variants(preset, chosen, models_dir)
        if removed:
            names = ", ".join(p.name for p in removed)
            print(f"[{chosen}] Rimossi {len(removed)} file del preset ({freed_gb:.2f} GB liberati): {names}")

    all_after, _present_after, missing_after, _ = variant_files_status(models_dir, var)
    if not all_after:
        raise FileNotFoundError(
            f"File GGUF mancanti dopo il download in {models_dir}: {', '.join(missing_after)}"
        )

    if not skip_sha256:
        for idx, entry in enumerate(shard_entries, start=1):
            fname = str(entry["filename"])
            shard_path = models_dir / fname
            expected_sha = (entry.get("sha256") or "").strip().lower() or None
            if not expected_sha:
                expected_sha = fetch_hf_expected_sha256(
                    str(var["repo_id"]),
                    str(var.get("revision", "main")),
                    fname,
                )
            actual_sha = compute_sha256(shard_path)
            tag = f"{chosen}[{idx}/{len(shard_entries)}]" if len(shard_entries) > 1 else chosen
            print(f"[{tag}] SHA256 locale  : {actual_sha}")
            if expected_sha:
                print(f"[{tag}] SHA256 atteso  : {expected_sha}")
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA256 MISMATCH per {shard_path.name}: atteso {expected_sha}, ottenuto {actual_sha}. "
                        "File potenzialmente corrotto o incompleto."
                    )
                print(f"[{tag}] Verifica SHA256 OK.")
            else:
                print(
                    f"[{tag}] ATTENZIONE: SHA256 atteso non disponibile (preset senza sha256 e API HF non raggiungibile). "
                    "Copia l'hash locale nel preset per pinnarlo."
                )

    return target_file



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scarica e verifica modelli GGUF da preset Sistema One")
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--variant", type=str, default=None, help="Variante nel preset (es. iq4_xs, q4_k_m, base_iq4_xs)")
    parser.add_argument("--models-dir", type=Path, default=None, help="Directory di destinazione override")
    parser.add_argument("--list", action="store_true", help="Elenca le varianti del preset e lo stato su disco")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Elimina le altre quant dello stesso preset prima del download (strategia 1 alla volta)",
    )
    parser.add_argument("-y", "--yes", action="store_true", help="Conferma --replace senza prompt interattivo")
    parser.add_argument("--verify-only", action="store_true", help="Non scarica: verifica solo il file già presente")
    parser.add_argument("--skip-sha256", action="store_true", help="Salta verifica SHA256 (sconsigliato)")
    parser.add_argument("--vision", action="store_true", help="Non escludere file mmproj")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    try:
        if args.list:
            models_dir, rows = list_variants(args.preset, models_dir_override=args.models_dir)
            _print_variants_table(models_dir, rows)
            return

        if args.replace and not args.verify_only:
            preset = load_preset(args.preset)
            chosen, _ = resolve_variant(preset, args.variant)
            models_dir = args.models_dir or (_REPO_ROOT / str(preset.get("models_dir", "models/gguf")))
            candidates = find_replaceable_files(preset, chosen, models_dir)
            if candidates and not args.yes:
                names = ", ".join(c.name for c in candidates)
                if not sys.stdin.isatty():
                    raise RuntimeError(
                        f"--replace richiede conferma interattiva o `--yes` (trovati: {names})."
                    )
                ans = input(f"Rimuovere {len(candidates)} file del preset ({names})? [s/N]: ").strip().lower()
                if ans not in ("s", "si", "sì", "y", "yes"):
                    print("Operazione annullata dall'utente.")
                    return

        path = download_and_verify(
            args.preset,
            args.variant,
            models_dir_override=args.models_dir,
            verify_only=args.verify_only,
            skip_sha256=args.skip_sha256,
            include_vision=args.vision,
            replace_others=args.replace,
        )
        print(f"Modello pronto: {path}")
    except Exception as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
