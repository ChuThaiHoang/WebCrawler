"""Playwright + 'Mắt Thần' (All-Seeing Vision Engine) — Lightweight & Sandbox-Safe.

- Optional OpenCV with fast Pillow + NumPy edge-box fallback (~15MB total deps).
- WebP (quality=80, method=6) + smart max-edge downscaling for Set-of-Marks overlays.
- Local Ollama Vision with `keep_alive: 0` Hot-Swap VRAM for 4GB GPUs (GTX 1060).
- SSRF-guarded ephemeral Playwright capture (blocks private/metadata IPs, no persistent profile).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from webcrawler.web_research import append_audit_log, detect_injection_signals, validate_public_url, wrap_untrusted_content

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


def sha256_file(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA-256 via streaming chunks to avoid OOM on large media files."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk_bytes):
            h.update(block)
    return h.hexdigest()


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> str:
    """Compute 64-bit perceptual difference hash (dHash)."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    bits = "".join("1" if b else "0" for b in (pixels[:, 1:] > pixels[:, :-1]).flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def dhash_hamming(h1: str, h2: str) -> int:
    """Return Hamming distance between two hex dHash strings."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def extract_dominant_colors(image_path: str | Path, k: int = 5) -> list[str]:
    """Return top-k dominant HEX colors using fast 64x64 median-cut quantization."""
    with Image.open(image_path) as img:
        small = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        quantized = small.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette() or []
        counts = sorted(quantized.getcolors() or [], reverse=True)[:k]
    out: list[str] = []
    for _, idx in counts:
        base = idx * 3
        if base + 2 < len(palette):
            out.append(f"#{palette[base]:02x}{palette[base + 1]:02x}{palette[base + 2]:02x}")
    return out


def _detect_regions_pil_numpy(image_path: str | Path, max_boxes: int) -> list[dict[str, int]]:
    """Zero-OpenCV fallback: fast Pillow edge map + coarse grid connected components."""
    with Image.open(image_path) as img:
        w, h = img.size
        grid_w, grid_h = 160, max(90, int(160 * h / max(1, w)))
        edges = img.convert("L").resize((grid_w, grid_h)).filter(ImageFilter.FIND_EDGES)
        arr = np.asarray(edges, dtype=np.uint8) > 28

    visited = np.zeros_like(arr, dtype=bool)
    sx, sy = w / grid_w, h / grid_h
    boxes: list[dict[str, int]] = []

    ys, xs = np.where(arr)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        min_x = max_x = x0
        min_y = max_y = y0
        while stack:
            cy, cx = stack.pop()
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for ny in range(max(0, cy - 2), min(grid_h, cy + 3)):
                for nx in range(max(0, cx - 2), min(grid_w, cx + 3)):
                    if arr[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        bx, by = int(min_x * sx), int(min_y * sy)
        bw, bh = int((max_x - min_x + 1) * sx), int((max_y - min_y + 1) * sy)
        area = bw * bh
        if max(400, int(w * h * 0.002)) <= area <= int(w * h * 0.85) and bw >= 24 and bh >= 16:
            boxes.append({"x": bx, "y": by, "w": bw, "h": bh})

    boxes.sort(key=lambda b: (b["y"] // 40, b["x"]))
    return [{"mark_id": i, **b} for i, b in enumerate(boxes[:max_boxes], start=1)]


def detect_ui_regions(image_path: str | Path, max_boxes: int = 24) -> list[dict[str, int]]:
    """Detect salient UI cards/buttons/visual regions (OpenCV fast path or Pillow+NumPy fallback)."""
    if cv2 is None:
        return _detect_regions_pil_numpy(image_path, max_boxes)

    img = cv2.imread(str(image_path))
    if img is None:
        return []
    h, w = img.shape[:2]
    min_area = max(400, int(w * h * 0.002))
    max_area = int(w * h * 0.85)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 140)
    dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if min_area <= bw * bh <= max_area and bw >= 24 and bh >= 16:
            boxes.append({"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)})
    boxes.sort(key=lambda b: (b["y"] // 40, b["x"]))
    return [{"mark_id": i, **b} for i, b in enumerate(boxes[:max_boxes], start=1)]


def render_set_of_marks(
    image_path: str | Path,
    boxes: list[dict[str, int]],
    output_path: str | Path,
    max_dim: int = 1024,
    webp_quality: int = 80,
) -> str:
    """Draw numbered Set-of-Marks (Mắt Thần) overlay, downscaled and WebP-compressed."""
    with Image.open(image_path) as img:
        canvas = img.convert("RGB")
        orig_w, orig_h = canvas.size
        scale = min(1.0, max_dim / max(orig_w, orig_h)) if max_dim > 0 else 1.0
        if scale < 1.0:
            canvas = canvas.resize(
                (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))),
                Image.Resampling.LANCZOS,
            )
        draw = ImageDraw.Draw(canvas)
        for box in boxes:
            x, y = int(box["x"] * scale), int(box["y"] * scale)
            w, h = int(box["w"] * scale), int(box["h"] * scale)
            mark = str(box.get("mark_id", "?"))
            draw.rectangle([x, y, x + w, y + h], outline="#FF3B30", width=2)
            tag_w = max(18, 8 * len(mark) + 6)
            draw.rectangle([x, max(0, y - 15), x + tag_w, max(15, y)], fill="#FF3B30")
            draw.text((x + 3, max(1, y - 13)), mark, fill="#FFFFFF")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".webp":
            canvas.save(out, format="WEBP", quality=webp_quality, method=6)
        else:
            canvas.save(out, optimize=True)
    return str(out)


def query_ollama_vision(
    image_path: str | Path,
    prompt: str = "Describe the UI layout, text, objects, and visual style concisely in Vietnamese.",
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Call local Ollama Vision with Hot-Swap VRAM (`keep_alive: 0` for 4GB GPUs)."""
    url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
    mdl = model or os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b")
    ka_raw = os.getenv("OLLAMA_KEEP_ALIVE", "0")
    keep_alive: int | str = 0 if ka_raw == "0" else ka_raw

    b64_img = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    payload = {
        "model": mdl,
        "prompt": prompt,
        "images": [b64_img],
        "stream": False,
        "keep_alive": keep_alive,
    }
    req = urllib.request.Request(
        f"{url}/api/generate",
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return {"provider": "ollama", "model": mdl, "caption": data.get("response", "").strip()}


def analyze_image_mat_than(
    image_path: str | Path,
    som_output_path: str | Path | None = None,
    use_vlm: bool = False,
    vlm_prompt: str | None = None,
    max_dim: int = 1024,
    precomputed_dhash: str | None = None,
) -> dict[str, Any]:
    """Run full 'Mắt Thần' visual analysis with compact WebP SoM overlay."""
    path = Path(image_path)
    sha256 = sha256_file(path)

    with Image.open(path) as img:
        width, height = img.size
        img_format = img.format or path.suffix.lstrip(".").upper()

    dhash = precomputed_dhash or compute_dhash(path)
    palette = extract_dominant_colors(path, k=5)
    boxes = detect_ui_regions(path)

    som_file = None
    if som_output_path:
        som_file = render_set_of_marks(path, boxes, som_output_path, max_dim=max_dim)

    vlm_result = None
    if use_vlm:
        try:
            vlm_result = query_ollama_vision(
                som_file or path,
                prompt=vlm_prompt
                or "Analyze this image and numbered red UI marks. Return key text, components, and visual structure.",
            )
        except Exception as exc:  # pragma: no cover
            vlm_result = {"provider": "ollama", "error": str(exc)}

    summary = (
        f"Image {path.name} ({width}x{height} {img_format}), "
        f"{len(boxes)} detected visual/UI regions, dominant palette {', '.join(palette)}."
    )
    if vlm_result and vlm_result.get("caption"):
        summary = f"{summary} VLM: {vlm_result['caption']}"

    return {
        "source_path": str(path),
        "sha256": sha256,
        "dhash": dhash,
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 4) if height else 0.0,
        "format": img_format,
        "dominant_colors": palette,
        "detected_regions_count": len(boxes),
        "regions": boxes,
        "som_overlay_path": som_file,
        "vlm": vlm_result,
        "visual_summary": summary,
    }


def playwright_capture_target(
    url: str,
    output_dir: str | Path,
    headless: bool = True,
    wait_ms: int = 2000,
    use_vlm: bool = False,
    max_dim: int = 1280,
) -> dict[str, Any]:
    """Capture public webpage via isolated ephemeral Playwright + Mắt Thần with SSRF blocking."""
    safe_url = validate_public_url(url)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return {
            "status": "playwright_not_installed",
            "url": safe_url,
            "hint": (
                "Install Python Playwright (`pip install playwright && playwright install chromium`) "
                "or invoke the `@playwright/mcp` server configured in mcp.json."
            ),
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    screenshot_path = out_dir / "capture_full.jpg"
    som_path = out_dir / "capture_som_mat_than.webp"

    intercepted_images: set[str] = set()
    intercepted_videos: set[str] = set()
    intercepted_apis: set[str] = set()

    proxy_url = os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or os.getenv("ALL_PROXY")
    launch_kwargs: dict[str, Any] = {
        "headless": headless,
        "args": ["--disable-webrtc", "--disable-gpu-sandbox"],
    }
    if proxy_url:
        launch_kwargs["proxy"] = {"server": proxy_url}

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(viewport={"width": 1280, "height": 800}, permissions=[])
        page = context.new_page()

        def _guard_route(route: Any) -> None:
            try:
                validate_public_url(route.request.url)
                route.continue_()
            except ValueError:
                route.abort("blockedbyclient")

        def _on_response(resp: Any) -> None:
            ct = (resp.headers.get("content-type") or "").lower()
            rurl = resp.url
            if "image/" in ct:
                intercepted_images.add(rurl)
            elif "video/" in ct or any(ext in rurl.lower() for ext in (".mp4", ".webm", ".m3u8")):
                intercepted_videos.add(rurl)
            elif "application/json" in ct:
                intercepted_apis.add(rurl)

        page.route("**/*", _guard_route)
        page.on("response", _on_response)
        page.goto(safe_url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(wait_ms)

        title = page.title()
        body_text = page.inner_text("body")
        page.screenshot(path=str(screenshot_path), full_page=True, type="jpeg", quality=82)
        context.close()
        browser.close()

    vision = analyze_image_mat_than(
        screenshot_path, som_output_path=som_path, use_vlm=use_vlm, max_dim=max_dim
    )
    text_file = out_dir / "capture_text.txt"
    text_file.write_text(body_text, encoding="utf-8")
    append_audit_log("playwright_capture", safe_url, "ok", {"chars": len(body_text)})

    return {
        "status": "ok",
        "url": safe_url,
        "title": title,
        "text_file": str(text_file),
        "text_chars": len(body_text),
        "injection_signals": detect_injection_signals(body_text),
        "untrusted_content": wrap_untrusted_content(body_text, safe_url),
        "screenshot_path": str(screenshot_path),
        "som_overlay_path": str(som_path),
        "intercepted_images": sorted(intercepted_images),
        "intercepted_videos": sorted(intercepted_videos),
        "intercepted_apis": sorted(intercepted_apis),
        "mat_than_vision": vision,
    }
