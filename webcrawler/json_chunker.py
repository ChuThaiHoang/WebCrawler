"""Semantic Chunker & High-Compression JSON/JSONL Training Dataset Exporter.

- Compact JSON serialization (`separators=(",", ":")`) + Gzip level-9 by default
  (directly readable by Unsloth & Hugging Face `datasets`).
- Perceptual dHash Hamming deduplication (<= 4 bits) for images & video keyframes,
  matching `multimodal_harvester.py`.
- Grounded, source-faithful training prompts with prompt-injection metadata preserved.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from webcrawler.playwright_eye import dhash_hamming


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start, n = 0, len(cleaned)
    step_floor = max(1, chunk_size - overlap)

    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            boundary = max(
                cleaned.rfind("\n\n", start + step_floor // 2, end),
                cleaned.rfind(". ", start + step_floor // 2, end),
                cleaned.rfind("\n", start + step_floor // 2, end),
            )
            if boundary > start:
                end = boundary + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return chunks


def _chunk_id(source: str, modality: str, idx: int, text: str) -> str:
    return hashlib.sha256(f"{modality}|{source}|{idx}|{text}".encode("utf-8", errors="replace")).hexdigest()[:16]


def _dump_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _write_blob(path: Path, text_data: str, compress: bool) -> tuple[str, int, int]:
    raw_bytes = text_data.encode("utf-8")
    if compress:
        gz_path = path.with_name(path.name + ".gz")
        with gzip.open(gz_path, "wb", compresslevel=9) as fh:
            fh.write(raw_bytes)
        return str(gz_path), len(raw_bytes), gz_path.stat().st_size
    path.write_bytes(raw_bytes)
    return str(path), len(raw_bytes), len(raw_bytes)


def _source_label(source: str) -> str:
    if source.startswith(("http://", "https://")):
        return source
    return Path(source).name


def _is_near_dup_dhash(dhash: str, seen: list[str], max_hamming: int) -> bool:
    return bool(dhash) and any(dhash_hamming(dhash, prev) <= max_hamming for prev in seen)


def build_training_datasets(
    harvest_bundle: dict[str, Any],
    output_dir: str | Path,
    chunk_size: int = 800,
    overlap: int = 120,
    min_chunk_chars: int = 20,
    dedup_hamming: int = 4,
    compress: bool = True,
    system_prompt: str = (
        "Bạn là trợ lý nghiên cứu AI chính xác, trích dẫn trung thực nội dung "
        "đa phương thức (văn bản, hình ảnh, video) từ nguồn đã thu thập."
    ),
) -> dict[str, Any]:
    """Chunk harvested records, deduplicate by SHA-256 & perceptual dHash, and export compact JSON/JSONL."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    seen_text_hashes: set[str] = set()
    seen_image_dhashes: list[str] = []

    all_chunks: list[dict[str, Any]] = []
    sharegpt_rows: list[dict[str, Any]] = []
    alpaca_rows: list[dict[str, Any]] = []
    chatml_rows: list[dict[str, Any]] = []
    vlm_rows: list[dict[str, Any]] = []
    duplicates_dropped = 0

    for rec in harvest_bundle.get("records", []):
        modality = rec.get("modality", "text")
        source = rec.get("source", "")
        label = _source_label(source)
        rec_meta = rec.get("metadata") or {}

        if modality == "text":
            injection_signals = rec_meta.get("injection_signals") or []
            for idx, piece in enumerate(chunk_text(rec.get("content", ""), chunk_size, overlap)):
                if len(piece) < min_chunk_chars:
                    continue
                h = hashlib.sha256(piece.encode("utf-8")).hexdigest()
                if h in seen_text_hashes:
                    duplicates_dropped += 1
                    continue
                seen_text_hashes.add(h)
                cid = _chunk_id(source, modality, idx, piece)
                all_chunks.append(
                    {
                        "chunk_id": cid,
                        "modality": "text",
                        "source": source,
                        "chunk_index": idx,
                        "char_count": len(piece),
                        "sha256": h,
                        "injection_signals": injection_signals,
                        "text": piece,
                    }
                )
                user_q = f"Trích xuất nguyên văn đoạn dữ liệu tham chiếu #{idx + 1} từ nguồn {label}:"
                sharegpt_rows.append(
                    {
                        "id": cid,
                        "conversations": [
                            {"from": "system", "value": system_prompt},
                            {"from": "human", "value": user_q},
                            {"from": "gpt", "value": piece},
                        ],
                        "metadata": {"source": source, "modality": "text", "injection_signals": injection_signals},
                    }
                )
                alpaca_rows.append(
                    {"instruction": user_q, "input": f"source={label};chunk={idx + 1}", "output": piece}
                )
                chatml_rows.append(
                    {
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_q},
                            {"role": "assistant", "content": piece},
                        ]
                    }
                )

        elif modality == "image":
            dhash = rec.get("dhash", "")
            if _is_near_dup_dhash(dhash, seen_image_dhashes, dedup_hamming):
                duplicates_dropped += 1
                continue
            if dhash:
                seen_image_dhashes.append(dhash)
            summary = rec.get("content", "")
            cid = _chunk_id(source, modality, 0, summary)
            all_chunks.append(
                {
                    "chunk_id": cid,
                    "modality": "image",
                    "source": source,
                    "dhash": dhash,
                    "som_overlay_path": rec_meta.get("som_overlay_path"),
                    "dominant_colors": rec_meta.get("dominant_colors", []),
                    "regions": rec_meta.get("regions", []),
                    "text": summary,
                }
            )
            prompt = "Quan sát ảnh (và lớp Mắt Thần Set-of-Marks nếu có), mô tả bố cục, bảng màu và các vùng giao diện."
            vlm_rows.append(
                {
                    "id": cid,
                    "images": [source],
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"<image>\n{prompt}"},
                        {"role": "assistant", "content": summary},
                    ],
                }
            )
            sharegpt_rows.append(
                {
                    "id": cid,
                    "conversations": [
                        {"from": "system", "value": system_prompt},
                        {"from": "human", "value": f"{prompt} ({label})"},
                        {"from": "gpt", "value": summary},
                    ],
                    "metadata": {"source": source, "modality": "image", "dhash": dhash},
                }
            )

        elif modality == "video":
            for kf in rec.get("keyframes", []):
                dhash = kf.get("dhash", "")
                if _is_near_dup_dhash(dhash, seen_image_dhashes, dedup_hamming):
                    duplicates_dropped += 1
                    continue
                if dhash:
                    seen_image_dhashes.append(dhash)
                idx = int(kf.get("frame_index", 0))
                seg_text = f"[{kf.get('start_sec')}s - {kf.get('end_sec')}s] {kf.get('visual_summary', '')}"
                cid = _chunk_id(source, "video_keyframe", idx, seg_text)
                all_chunks.append(
                    {
                        "chunk_id": cid,
                        "modality": "video_keyframe",
                        "source": source,
                        "frame_index": idx,
                        "start_sec": kf.get("start_sec"),
                        "end_sec": kf.get("end_sec"),
                        "frame_path": kf.get("frame_path"),
                        "som_overlay_path": kf.get("som_overlay_path"),
                        "dhash": dhash,
                        "text": seg_text,
                    }
                )
                vlm_rows.append(
                    {
                        "id": cid,
                        "images": [kf.get("frame_path")],
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": f"<image>\nPhân tích khung hình video tại {kf.get('start_sec')}s - {kf.get('end_sec')}s.",
                            },
                            {"role": "assistant", "content": seg_text},
                        ],
                    }
                )
                chatml_rows.append(
                    {
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": f"Mô tả phân đoạn video {label} ({kf.get('start_sec')}s-{kf.get('end_sec')}s).",
                            },
                            {"role": "assistant", "content": seg_text},
                        ]
                    }
                )

    total_raw = 0
    total_disk = 0
    outputs: dict[str, str] = {}

    blobs = [
        (
            "chunks_json",
            out / "chunks.json",
            _dump_compact(
                {
                    "schema_version": "2.0.0",
                    "total_chunks": len(all_chunks),
                    "duplicates_dropped": duplicates_dropped,
                    "chunks": all_chunks,
                }
            ),
        ),
        ("sharegpt_jsonl", out / "train_sharegpt.jsonl", "\n".join(_dump_compact(r) for r in sharegpt_rows)),
        ("alpaca_jsonl", out / "train_alpaca.jsonl", "\n".join(_dump_compact(r) for r in alpaca_rows)),
        ("chatml_jsonl", out / "train_chatml.jsonl", "\n".join(_dump_compact(r) for r in chatml_rows)),
        ("vlm_multimodal_jsonl", out / "train_vlm_multimodal.jsonl", "\n".join(_dump_compact(r) for r in vlm_rows)),
    ]

    for key, path, payload in blobs:
        saved, raw_b, disk_b = _write_blob(path, payload + ("\n" if payload else ""), compress=compress)
        outputs[key] = saved
        total_raw += raw_b
        total_disk += disk_b

    ratio = round((1.0 - (total_disk / total_raw)) * 100.0, 2) if total_raw > 0 else 0.0
    return {
        "total_chunks": len(all_chunks),
        "duplicates_dropped": duplicates_dropped,
        "compressed": compress,
        "raw_bytes": total_raw,
        "disk_bytes": total_disk,
        "space_saved_pct": ratio,
        "counts": {
            "sharegpt": len(sharegpt_rows),
            "alpaca": len(alpaca_rows),
            "chatml": len(chatml_rows),
            "vlm_multimodal": len(vlm_rows),
        },
        "files": outputs,
    }
