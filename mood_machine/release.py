"""
Release packaging — produces a distributable bundle from pipeline output.

Collects all generated assets (master, instrumental, stems, lyrics) and writes
structured metadata JSON plus a ZIP archive ready for GitHub Releases.
"""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import mood_machine


def build_metadata(result: dict, config_raw: dict | None = None) -> dict:
    """Build a release metadata dict from the pipeline result.

    *result* is the dict returned by ``MoodMachinePipeline.generate()``.
    """
    cfg = config_raw or result.get("config", {})

    meta: dict = {
        "schema_version": 1,
        "generator": "mood-machine",
        "generator_version": mood_machine.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "title": result.get("title", "Untitled"),
        "mood": cfg.get("mood", "unknown"),
        "bpm": cfg.get("bpm"),
        "key": cfg.get("key"),
        "duration_seconds": result.get("duration_seconds"),
        "vocal_engine": cfg.get("vocal_engine", "gtts"),
        "seed": cfg.get("seed"),
        "quality": result.get("quality"),
        "files": {},
    }

    # Catalogue files that were actually produced
    for key in (
        "output_path",
        "mp3_path",
        "instrumental_path",
        "lyrics_path",
        "stem_paths",
    ):
        val = result.get(key)
        if val is None:
            continue
        if isinstance(val, list):
            meta["files"][key] = [Path(p).name for p in val]
        else:
            meta["files"][key] = Path(val).name

    return meta


def write_metadata(meta: dict, dest: Path) -> Path:
    """Serialise *meta* to a pretty-printed JSON file at *dest*."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    return dest


def package_release(
    result: dict,
    output_dir: str | Path = "output",
) -> dict[str, Path]:
    """Package all pipeline outputs into a release-ready ZIP + metadata.

    Returns a dict with keys ``zip_path``, ``metadata_path``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Build metadata ───────────────────────────────────────────────
    meta = build_metadata(result)
    title_slug = _slugify(result.get("title", "untitled"))
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bundle_name = f"{title_slug}_{ts}"

    meta_path = output_dir / f"{bundle_name}_metadata.json"
    write_metadata(meta, meta_path)

    # ── Collect files to bundle ──────────────────────────────────────
    files_to_zip: list[Path] = [meta_path]

    for key in ("output_path", "mp3_path", "instrumental_path", "lyrics_path"):
        val = result.get(key)
        if val and Path(val).exists():
            files_to_zip.append(Path(val))

    stem_paths = result.get("stem_paths", [])
    for sp in stem_paths:
        p = Path(sp)
        if p.exists():
            files_to_zip.append(p)

    # ── Create ZIP ───────────────────────────────────────────────────
    zip_path = output_dir / f"{bundle_name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_zip:
            # Stems go into a stems/ subdirectory inside the zip
            if "stem_" in fp.name:
                arcname = f"stems/{fp.name}"
            else:
                arcname = fp.name
            zf.write(fp, arcname)

    print(f"\n  📦 Release bundle: {zip_path}")
    print(f"     Metadata:       {meta_path}")
    print(f"     Files bundled:  {len(files_to_zip)}")

    return {
        "zip_path": zip_path,
        "metadata_path": meta_path,
        "bundle_name": bundle_name,
    }


def _slugify(text: str) -> str:
    """Turn a title into a safe filename slug."""
    safe = "".join(c if c.isalnum() or c in " -_" else "" for c in text)
    return safe.strip().replace(" ", "_").lower()
