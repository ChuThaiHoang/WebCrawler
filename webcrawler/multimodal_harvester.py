"""Multimodal Harvester for Text, Image, and Video — Size- & Memory-Optimized.

- Saves Set-of-Marks overlays and extracted video keyframes as scaled WebP.
- Prunes near-duplicate video keyframes via dHash Hamming distance (<= 4) BEFORE
  rendering SoM overlays or calling VLM (saves GPU/time on redundant frames).
- Streams SHA-256 hashing in 1 MiB blocks to avoid OOM on large videos.
- Uses path-hashed output names to prevent collisions across subdirectories.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from webcrawler.playwright_eye import analyze_image_mat_than, compute_dhash, dhash_hamming, sha256_file
from webcrawler.web_research import html_to_structured_extract

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".json", ".jsonl", ".yaml", ".yml",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".cpp", ".c", ".css", ".sql",
}
HTML_EXTS = {".html", ".htm"}
PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _unique_stem(path: Path) -> str:
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{path.stem}_{digest}"


def harvest_text_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in HTML_EXTS:
        raw = path.read_text(encoding="utf-8", errors="replace")
        extracted = html_to_structured_extract(raw, base_url=path.as_uri())
        content = extracted["text"]
        extra: dict[str, Any] = {
            "title": extracted["title"],
            "discovered_images": extracted["images"],
            "discovered_videos": extracted["videos"],
            "injection_signals": extracted["injection_signals"],
        }
    elif suffix in PDF_EXTS:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            content = "\n\n".join((page.extract_text() or "") for page in reader.pages)
            extra = {"page_count": len(reader.pages)}
        except ImportError:
            content = ""
            extra = {"error": "pypdf not installed"}
    else:
        content = path.read_text(encoding="utf-8", errors="replace")
        extra = {"extension": suffix}

    return {
        "modality": "text",
        "source": str(path),
        "sha256": _sha256_text(content),
        "content": content,
        "char_count": len(content),
        "metadata": extra,
    }


def harvest_image_file(
    path: Path,
    work_dir: Path,
    use_vlm: bool = False,
    max_dim: int = 1024,
) -> dict[str, Any]:
    som_path = work_dir / "som_overlays" / f"{_unique_stem(path)}_som.webp"
    vision = analyze_image_mat_than(
        path, som_output_path=som_path, use_vlm=use_vlm, max_dim=max_dim
    )
    return {
        "modality": "image",
        "source": str(path),
        "sha256": vision["sha256"],
        "dhash": vision["dhash"],
        "content": vision["visual_summary"],
        "metadata": vision,
    }


def _ffprobe_video(path: Path) -> dict[str, Any]:
    if not shutil.which("ffprobe"):
        return {"error": "ffprobe not found"}
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()}
    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    return {
        "duration_sec": float(fmt.get("duration", 0.0) or 0.0),
        "size_bytes": int(fmt.get("size", 0) or 0),
        "codec": v_stream.get("codec_name", ""),
        "width": int(v_stream.get("width", 0) or 0),
        "height": int(v_stream.get("height", 0) or 0),
        "fps": v_stream.get("r_frame_rate", ""),
    }


def harvest_video_file(
    path: Path,
    work_dir: Path,
    keyframe_interval_sec: float = 2.0,
    max_keyframes: int = 12,
    use_vlm: bool = False,
    max_dim: int = 960,
    dedup_hamming: int = 4,
) -> dict[str, Any]:
    """Extract scaled WebP keyframes via FFmpeg and prune near-duplicates BEFORE SoM/VLM."""
    meta = _ffprobe_video(path)
    frames_dir = work_dir / "video_keyframes" / _unique_stem(path)
    frames_dir.mkdir(parents=True, exist_ok=True)
    keyframes: list[dict[str, Any]] = []
    seen_hashes: list[str] = []

    if shutil.which("ffmpeg"):
        vf = f"fps=1/{max(0.5, keyframe_interval_sec)},scale='min({max_dim},iw)':-2:flags=lanczos"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(path),
                "-vf", vf,
                "-frames:v", str(max_keyframes),
                "-c:v", "libwebp", "-quality", "78",
                str(frames_dir / "frame_%04d.webp"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        for idx, frame_file in enumerate(sorted(frames_dir.glob("frame_*.webp"))):
            dh = compute_dhash(frame_file)
            if any(dhash_hamming(dh, prev) <= dedup_hamming for prev in seen_hashes):
                frame_file.unlink(missing_ok=True)
                continue
            seen_hashes.append(dh)
            som_file = frames_dir / f"{frame_file.stem}_som.webp"
            vision = analyze_image_mat_than(
                frame_file,
                som_output_path=som_file,
                use_vlm=use_vlm,
                max_dim=max_dim,
                precomputed_dhash=dh,
            )
            keyframes.append(
                {
                    "frame_index": idx,
                    "start_sec": round(idx * keyframe_interval_sec, 2),
                    "end_sec": round((idx + 1) * keyframe_interval_sec, 2),
                    "frame_path": str(frame_file),
                    "som_overlay_path": str(som_file),
                    "dhash": dh,
                    "visual_summary": vision["visual_summary"],
                    "dominant_colors": vision["dominant_colors"],
                    "detected_regions_count": vision["detected_regions_count"],
                }
            )

    file_sha = sha256_file(path)
    combined_summary = (
        f"Video {path.name} (duration={meta.get('duration_sec', 0):.2f}s, "
        f"{meta.get('width', 0)}x{meta.get('height', 0)}, {len(keyframes)} unique keyframes)."
    )
    return {
        "modality": "video",
        "source": str(path),
        "sha256": file_sha,
        "content": combined_summary,
        "keyframes": keyframes,
        "metadata": meta,
    }


def harvest_path(
    input_path: str | Path,
    work_dir: str | Path,
    keyframe_interval_sec: float = 2.0,
    max_keyframes: int = 12,
    use_vlm: bool = False,
    max_dim: int = 1024,
    workers: int | None = None,
) -> dict[str, Any]:
    """Harvest a file or folder recursively for text, image, and video assets."""
    src = Path(input_path)
    out_work = Path(work_dir)
    out_work.mkdir(parents=True, exist_ok=True)

    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
    records: list[dict[str, Any]] = []
    skipped: list[str] = []

    def _process(f: Path) -> tuple[str, Any]:
        ext = f.suffix.lower()
        if ext in TEXT_EXTS or ext in HTML_EXTS or ext in PDF_EXTS:
            return ("ok", harvest_text_file(f))
        if ext in IMAGE_EXTS:
            return ("ok", harvest_image_file(f, out_work, use_vlm=use_vlm, max_dim=max_dim))
        if ext in VIDEO_EXTS:
            return (
                "ok",
                harvest_video_file(
                    f,
                    out_work,
                    keyframe_interval_sec=keyframe_interval_sec,
                    max_keyframes=max_keyframes,
                    use_vlm=use_vlm,
                    max_dim=min(max_dim, 960),
                ),
            )
        return ("skip", str(f))

    # Serialize when VLM is active so 4GB VRAM GPUs never run concurrent Ollama vision loads.
    max_workers = 1 if use_vlm else max(1, min(workers or (os.cpu_count() or 2), 8))
    if max_workers == 1 or len(files) <= 1:
        results = [_process(f) for f in files]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_process, files))

    for kind, item in results:
        if kind == "ok":
            records.append(item)
        else:
            skipped.append(item)

    return {
        "input_path": str(src),
        "total_records": len(records),
        "counts_by_modality": {
            "text": sum(1 for r in records if r["modality"] == "text"),
            "image": sum(1 for r in records if r["modality"] == "image"),
            "video": sum(1 for r in records if r["modality"] == "video"),
        },
        "skipped_files": skipped,
        "records": records,
    }
