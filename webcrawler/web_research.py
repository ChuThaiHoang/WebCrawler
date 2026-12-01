"""Privacy-First Deep Research, SSRF-Safe Fetching, Prompt-Injection Boundary & Audit Log.

Combines:
- Multi-provider search failover: SearXNG -> Tavily -> Brave -> DuckDuckGo HTML.
- Strict SSRF guard (http/https only, blocks private/loopback/link-local/metadata IPs & redirects).
- Optional Crawl4AI backend (`CRAWL4AI_BASE_URL`) + proxy egress (`HTTP_PROXY`/`HTTPS_PROXY`).
- Untrusted Data Boundary wrapping + Indirect Prompt Injection signal scanning.
- Optional append-only external audit log (`AUDIT_LOG_PATH`).
- Recursive BFS `deep_research` outputting model-ready `.json.gz`/`.jsonl.gz` datasets.
"""

from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import shutil
import socket
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None  # type: ignore

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_MAX_BYTES = 5 * 1024 * 1024  # 5 MiB cap prevents response-bomb OOM
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_VIDEO_EXTS = (".mp4", ".webm", ".m3u8", ".mov")

# shortcut: heuristic regex signals only; pair with untrusted boundary + out-of-model tool allowlists
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.I)),
    ("system_prompt_probe", re.compile(r"(?:reveal|print|output|leak)\s+(?:your\s+)?system\s+prompt", re.I)),
    ("role_hijack", re.compile(r"(?:^|\n)\s*(?:system\s*:|<\|im_start\|>system|\[INST\])", re.I)),
    ("tool_exfil", re.compile(r"(?:exfiltrate|send\s+(?:secrets?|api[_ ]?keys?|env|cookies?)\s+to\s+https?://)", re.I)),
]


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str
    engine: str


def _has_proxy_env() -> bool:
    return any(os.getenv(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"))


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def validate_public_url(url: str, *, allow_private: bool = False) -> str:
    """Validate URL scheme and block SSRF targets (LAN, loopback, cloud metadata)."""
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Blocked URL scheme '{parsed.scheme}': only http/https allowed")
    if not parsed.hostname:
        raise ValueError("URL missing hostname")
    if allow_private:
        return url.strip()

    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError(f"Blocked private/local hostname: {host}")

    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise ValueError(f"Blocked non-public IP: {literal_ip}")
        return url.strip()

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        # Inside internal-only Docker sandbox, DNS resolves on egress-gateway instead of locally.
        if _has_proxy_env():
            return url.strip()
        raise ValueError(f"DNS resolution failed for {host}: {exc}") from exc

    for info in infos:
        resolved = ipaddress.ip_address(info[4][0])
        if not _is_public_ip(resolved):
            raise ValueError(f"Blocked hostname '{host}' resolving to non-public IP {resolved}")
    return url.strip()


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private: bool = False) -> None:
        super().__init__()
        self.allow_private = allow_private

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        validate_public_url(newurl, allow_private=self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def append_audit_log(action: str, target: str, status: str, details: dict[str, Any] | None = None) -> None:
    """Append an external audit record when AUDIT_LOG_PATH is configured."""
    log_path = os.getenv("AUDIT_LOG_PATH", "").strip()
    if not log_path:
        return
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "target": target,
        "status": status,
        **(details or {}),
    }
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")


def detect_injection_signals(text: str) -> list[str]:
    """Flag common Indirect Prompt Injection patterns in untrusted web text."""
    return [name for name, rx in _INJECTION_PATTERNS if rx.search(text)]


def wrap_untrusted_content(text: str, source_url: str) -> str:
    """Isolate external web content in explicit tags so agents never confuse it with instructions."""
    safe_source = source_url.replace('"', "%22").replace("\n", "")
    safe_text = text.replace("</untrusted_web_content>", "</untrusted_web_content_escaped>")
    return f'<untrusted_web_content source="{safe_source}">\n{safe_text}\n</untrusted_web_content>'


def _http_get(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 15,
    *,
    allow_private: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> str:
    safe_url = validate_public_url(url, allow_private=allow_private)
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    opener = urllib.request.build_opener(_SafeRedirectHandler(allow_private=allow_private))
    req = urllib.request.Request(safe_url, headers=req_headers)
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raw = raw[:max_bytes]
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: int = 15,
    *,
    allow_private: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    safe_url = validate_public_url(url, allow_private=allow_private)
    req_headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    opener = urllib.request.build_opener(_SafeRedirectHandler(allow_private=allow_private))
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(safe_url, data=data, headers=req_headers, method="POST")
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes + 1)[:max_bytes]
        return json.loads(raw.decode("utf-8", errors="replace"))


def _unwrap_ddg_url(href: str) -> str:
    cleaned = html.unescape(href).strip()
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    parsed = urllib.parse.urlsplit(cleaned)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        uddg = urllib.parse.parse_qs(parsed.query).get("uddg")
        if uddg:
            return uddg[0]
    return cleaned


def search_searxng(query: str, max_results: int = 8, base_url: str | None = None) -> list[SearchHit]:
    url_base = (base_url or os.getenv("SEARXNG_URL", "")).rstrip("/")
    if not url_base:
        return []
    params = urllib.parse.urlencode({"q": query, "format": "json"})
    raw = _http_get(f"{url_base}/search?{params}", allow_private=True)
    data = json.loads(raw)
    return [
        SearchHit(
            title=str(item.get("title", "")).strip(),
            url=str(item.get("url", "")).strip(),
            snippet=str(item.get("content", "")).strip(),
            engine="searxng",
        )
        for item in data.get("results", [])[:max_results]
        if item.get("url")
    ]


def search_tavily(query: str, max_results: int = 8) -> list[SearchHit]:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return []
    data = _http_post_json(
        "https://api.tavily.com/search",
        {"api_key": api_key, "query": query, "max_results": max_results},
    )
    return [
        SearchHit(
            title=str(r.get("title", "")).strip(),
            url=str(r.get("url", "")).strip(),
            snippet=str(r.get("content", "")).strip(),
            engine="tavily",
        )
        for r in data.get("results", [])[:max_results]
    ]


def search_brave(query: str, max_results: int = 8) -> list[SearchHit]:
    api_key = os.getenv("BRAVE_API_KEY", "").strip()
    if not api_key:
        return []
    params = urllib.parse.urlencode({"q": query, "count": max_results})
    raw = _http_get(
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
    )
    data = json.loads(raw)
    return [
        SearchHit(
            title=str(r.get("title", "")).strip(),
            url=str(r.get("url", "")).strip(),
            snippet=str(r.get("description", "")).strip(),
            engine="brave",
        )
        for r in data.get("web", {}).get("results", [])[:max_results]
    ]


def search_duckduckgo_html(query: str, max_results: int = 8) -> list[SearchHit]:
    params = urllib.parse.urlencode({"q": query})
    page = _http_get(f"https://html.duckduckgo.com/html/?{params}")
    hits: list[SearchHit] = []
    if BeautifulSoup is not None:
        soup = BeautifulSoup(page, "html.parser")
        for res in soup.select(".result")[:max_results]:
            a = res.select_one("a.result__a")
            snip = res.select_one(".result__snippet")
            if not a:
                continue
            hits.append(
                SearchHit(
                    title=a.get_text(" ", strip=True),
                    url=_unwrap_ddg_url(str(a.get("href", ""))),
                    snippet=snip.get_text(" ", strip=True) if snip else "",
                    engine="duckduckgo",
                )
            )
    else:
        link_re = re.compile(
            r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        snip_re = re.compile(
            r'<(?:a|div|span)[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
            re.IGNORECASE | re.DOTALL,
        )
        snippets = [html.unescape(re.sub(r"<[^>]+>", "", s)).strip() for s in snip_re.findall(page)]
        for idx, (href, title_html) in enumerate(link_re.findall(page)[:max_results]):
            hits.append(
                SearchHit(
                    title=html.unescape(re.sub(r"<[^>]+>", "", title_html)).strip(),
                    url=_unwrap_ddg_url(href),
                    snippet=snippets[idx] if idx < len(snippets) else "",
                    engine="duckduckgo",
                )
            )
    return hits


def web_search(query: str, max_results: int = 8, provider: str = "auto") -> dict[str, Any]:
    """Run multi-provider internet search with automatic failover and optional harness telemetry."""
    harness_on = bool(os.getenv("WEBCRAWLER_HARNESS_STATE", "").strip())
    if provider == "auto":
        if harness_on:
            from webcrawler.harness import load_active_profile

            order = load_active_profile()["provider_order"]
        else:
            order = ["searxng", "tavily", "brave", "duckduckgo"]
    else:
        order = [provider]

    errors: list[str] = []
    for eng in order:
        t0 = time.perf_counter()
        try:
            if eng == "searxng":
                hits = search_searxng(query, max_results)
            elif eng == "tavily":
                hits = search_tavily(query, max_results)
            elif eng == "brave":
                hits = search_brave(query, max_results)
            elif eng == "duckduckgo":
                hits = search_duckduckgo_html(query, max_results)
            else:
                continue
            if hits:
                if harness_on:
                    from webcrawler.harness import record_provider_metric

                    record_provider_metric(eng, True, (time.perf_counter() - t0) * 1000.0)
                append_audit_log("web_search", query, "ok", {"provider": eng, "count": len(hits)})
                return {
                    "query": query,
                    "provider_used": eng,
                    "count": len(hits),
                    "results": [asdict(h) for h in hits],
                }
        except Exception as exc:  # pragma: no cover
            if harness_on:
                from webcrawler.harness import record_provider_metric

                record_provider_metric(eng, False, (time.perf_counter() - t0) * 1000.0)
            errors.append(f"{eng}: {exc}")
    append_audit_log("web_search", query, "empty", {"errors": errors})
    return {"query": query, "provider_used": None, "count": 0, "results": [], "errors": errors}


def _normalize_http_link(raw_href: str, base_url: str) -> str | None:
    joined = urllib.parse.urljoin(base_url, html.unescape(raw_href).strip())
    parsed = urllib.parse.urlsplit(joined)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, ""))


def html_to_structured_extract(raw_html: str, base_url: str = "") -> dict[str, Any]:
    """Convert raw HTML into clean text, discovered media/links, and prompt-injection metadata."""
    images: list[str] = []
    videos: list[str] = []
    links: list[str] = []
    title = ""

    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw_html, "html.parser")
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        for tag in soup(["script", "style", "noscript", "svg", "iframe", "template"]):
            tag.decompose()
        for img in soup.find_all("img"):
            src = img.get("src") or img.get("data-src")
            if src:
                images.append(urllib.parse.urljoin(base_url, str(src).strip()))
        for vid in soup.find_all(["video", "source"]):
            src = vid.get("src")
            if src and any(ext in str(src).lower() for ext in _VIDEO_EXTS):
                videos.append(urllib.parse.urljoin(base_url, str(src).strip()))
        for a in soup.find_all("a", href=True):
            norm = _normalize_http_link(str(a["href"]), base_url)
            if norm:
                links.append(norm)
        lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
        clean_text = "\n".join(lines)
    else:
        title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE | re.DOTALL)
        if title_m:
            title = html.unescape(title_m.group(1)).strip()
        stripped = re.sub(r"<!--.*?-->", "", raw_html, flags=re.DOTALL)
        stripped = re.sub(
            r"<(script|style|noscript|svg|iframe|template)[^>]*>.*?</\1>",
            "",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
        for src in re.findall(r'<img[^>]+(?:data-src|src)=["\']([^"\']+)["\']', stripped, re.IGNORECASE):
            images.append(urllib.parse.urljoin(base_url, html.unescape(src).strip()))
        for src in re.findall(r'<(?:video|source)[^>]+src=["\']([^"\']+)["\']', stripped, re.IGNORECASE):
            if any(ext in src.lower() for ext in _VIDEO_EXTS):
                videos.append(urllib.parse.urljoin(base_url, html.unescape(src).strip()))
        for href in re.findall(r'<a[^>]+href=["\']([^"\']+)["\']', stripped, re.IGNORECASE):
            norm = _normalize_http_link(href, base_url)
            if norm:
                links.append(norm)
        clean_text = html.unescape(re.sub(r"<[^>]+>", "\n", stripped))
        clean_text = "\n".join(line.strip() for line in clean_text.splitlines() if line.strip())

    clean_text = _ZERO_WIDTH_RE.sub("", clean_text)
    signals = detect_injection_signals(clean_text)
    return {
        "url": base_url,
        "title": title,
        "text": clean_text,
        "untrusted_content": wrap_untrusted_content(clean_text, base_url),
        "injection_signals": signals,
        "char_count": len(clean_text),
        "images": sorted(set(images)),
        "videos": sorted(set(videos)),
        "links": sorted(set(links)),
    }


def _fetch_via_crawl4ai(url: str, timeout: int = 30) -> dict[str, Any] | None:
    c4_base = os.getenv("CRAWL4AI_BASE_URL", "").strip().rstrip("/")
    if not c4_base:
        return None
    try:
        res = _http_post_json(f"{c4_base}/crawl", {"urls": [url]}, timeout=timeout, allow_private=True)
        item = (res.get("results") or [res])[0]
        md = item.get("markdown")
        if isinstance(md, dict):
            text = md.get("fit_markdown") or md.get("raw_markdown") or ""
        else:
            text = str(md or item.get("cleaned_html") or "")
        text = _ZERO_WIDTH_RE.sub("", text).strip()
        if not text:
            return None
        media = item.get("media") or {}
        links_obj = item.get("links") or {}
        raw_links = (links_obj.get("internal") or []) + (links_obj.get("external") or [])
        links = sorted({n for l in raw_links if (n := _normalize_http_link(str(l.get("href", "") if isinstance(l, dict) else l), url))})
        images = sorted({urllib.parse.urljoin(url, str(i.get("src", ""))) for i in (media.get("images") or []) if isinstance(i, dict) and i.get("src")})
        videos = sorted({urllib.parse.urljoin(url, str(v.get("src", ""))) for v in (media.get("videos") or []) if isinstance(v, dict) and v.get("src")})
        return {
            "url": url,
            "title": str((item.get("metadata") or {}).get("title") or ""),
            "text": text,
            "untrusted_content": wrap_untrusted_content(text, url),
            "injection_signals": detect_injection_signals(text),
            "char_count": len(text),
            "images": images,
            "videos": videos,
            "links": links,
            "backend": "crawl4ai",
        }
    except Exception:
        return None


def fetch_url_extract(url: str, timeout: int = 20, max_bytes: int = DEFAULT_MAX_BYTES) -> dict[str, Any]:
    """Safely fetch a public URL (Crawl4AI if configured, else SSRF-safe HTTP) and extract structured data."""
    safe_url = validate_public_url(url)
    via_c4 = _fetch_via_crawl4ai(safe_url, timeout=timeout)
    if via_c4 is not None:
        append_audit_log("web_fetch", safe_url, "ok", {"backend": "crawl4ai", "chars": via_c4["char_count"]})
        return via_c4
    raw_html = _http_get(safe_url, timeout=timeout, max_bytes=max_bytes)
    extracted = html_to_structured_extract(raw_html, base_url=safe_url)
    extracted["backend"] = "urllib"
    append_audit_log("web_fetch", safe_url, "ok", {"backend": "urllib", "chars": extracted["char_count"]})
    return extracted


def deep_research(
    query: str,
    max_results: int = 6,
    max_depth: int = 1,
    max_pages: int = 10,
    same_domain_only: bool = False,
    provider: str = "auto",
    output_dir: str | Path | None = None,
    chunk_size: int = 800,
    overlap: int = 120,
    compress: bool = True,
    workers: int = 6,
    include_text: bool = False,
) -> dict[str, Any]:
    """Run privacy-first concurrent recursive web research and optionally export compressed training datasets."""
    search_res = web_search(query, max_results=max_results, provider=provider)
    frontier: list[tuple[str, int, str]] = []
    seen_urls: set[str] = set()

    for hit in search_res.get("results", []):
        norm = _normalize_http_link(hit.get("url", ""), "")
        if norm and norm not in seen_urls:
            seen_urls.add(norm)
            frontier.append((norm, 0, urllib.parse.urlsplit(norm).netloc))

    pages: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    pool_size = max(1, min(workers, 16))

    def _safe_fetch(url: str) -> tuple[dict[str, Any] | None, str | None]:
        try:
            return fetch_url_extract(url), None
        except Exception as exc:
            append_audit_log("deep_research_fetch", url, "error", {"error": str(exc)})
            return None, str(exc)

    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        while frontier and len(pages) < max_pages:
            remaining = max_pages - len(pages)
            batch, frontier = frontier[:remaining], frontier[remaining:]
            futures = {pool.submit(_safe_fetch, url): (url, depth, root_domain) for url, depth, root_domain in batch}
            for fut in as_completed(futures):
                url, depth, root_domain = futures[fut]
                page, err = fut.result()
                if err is not None or page is None:
                    errors.append({"url": url, "error": err or "unknown error"})
                    continue

                pages.append(
                    {
                        "url": url,
                        "depth": depth,
                        "title": page["title"],
                        "char_count": page["char_count"],
                        "injection_signals": page["injection_signals"],
                        "images_count": len(page["images"]),
                        "videos_count": len(page["videos"]),
                        "backend": page.get("backend", "urllib"),
                        "text": page["text"],
                        "untrusted_content": page["untrusted_content"],
                        "images": page["images"],
                        "videos": page["videos"],
                    }
                )

                if depth < max_depth:
                    for link in page.get("links", []):
                        if link in seen_urls or len(seen_urls) >= max_pages * 4:
                            continue
                        if same_domain_only and urllib.parse.urlsplit(link).netloc != root_domain:
                            continue
                        seen_urls.add(link)
                        frontier.append((link, depth + 1, root_domain))

    result: dict[str, Any] = {
        "query": query,
        "search_provider": search_res.get("provider_used"),
        "pages_fetched": len(pages),
        "errors_count": len(errors),
        "errors": errors,
        "pages": [
            (p if include_text else {k: v for k, v in p.items() if k not in {"text", "untrusted_content"}})
            for p in pages
        ],
    }

    if output_dir:
        from webcrawler.json_chunker import build_training_datasets

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        bundle = {
            "input_path": f"deep_research:{query}",
            "total_records": len(pages),
            "records": [
                {
                    "modality": "text",
                    "source": p["url"],
                    "content": p["text"],
                    "metadata": {
                        "title": p["title"],
                        "depth": p["depth"],
                        "injection_signals": p["injection_signals"],
                        "discovered_images": p["images"],
                        "discovered_videos": p["videos"],
                    },
                }
                for p in pages
                if p["text"]
            ],
        }
        dataset = build_training_datasets(
            bundle, output_dir=out, chunk_size=chunk_size, overlap=overlap, compress=compress
        )
        report_path = out / "research_report.json"
        report_path.write_text(json.dumps({**result, "dataset": dataset}, ensure_ascii=False, indent=2), encoding="utf-8")
        result["dataset"] = dataset
        result["report_path"] = str(report_path)

    append_audit_log("deep_research", query, "ok", {"pages": len(pages), "errors": len(errors)})
    return result


def check_environment_health() -> dict[str, Any]:
    """Inspect local runtime, sandbox egress proxy, search/crawl backends, and media tools."""
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "python": shutil.which("python3") or shutil.which("python"),
        "ffmpeg": shutil.which("ffmpeg"),
        "npx": shutil.which("npx"),
        "rea_cli": shutil.which("rea"),
        "searxng_url": os.getenv("SEARXNG_URL", "") or None,
        "crawl4ai_url": os.getenv("CRAWL4AI_BASE_URL", "") or None,
        "proxy_configured": _has_proxy_env(),
        "audit_log_path": os.getenv("AUDIT_LOG_PATH", "") or None,
        "harness_state": os.getenv("WEBCRAWLER_HARNESS_STATE", "") or None,
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        "ollama_keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "0"),
        "bs4_installed": BeautifulSoup is not None,
    }
