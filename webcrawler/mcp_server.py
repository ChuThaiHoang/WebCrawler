"""Pure-Python JSON-RPC 2.0 MCP Server (stdio) for WebCrawler Deep Research & Training Toolkit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from webcrawler import __version__
from webcrawler.agent import run_research_agent
from webcrawler.harness import load_active_profile, run_harness
from webcrawler.json_chunker import build_training_datasets
from webcrawler.multimodal_harvester import harvest_path
from webcrawler.playwright_eye import analyze_image_mat_than, playwright_capture_target
from webcrawler.rea_bridge import rea_ingest_and_chunk
from webcrawler.web_research import check_environment_health, deep_research, fetch_url_extract, web_search

SERVER_INFO = {"name": "webcrawler-deep-research", "version": __version__}
PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "health_check",
        "description": "Check Python, FFmpeg, Playwright MCP, SearXNG, Crawl4AI, proxy egress, audit log, and Ollama config.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "web_search",
        "description": "Privacy-first internet search via SearXNG -> Tavily -> Brave -> DuckDuckGo failover.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 8},
                "provider": {"type": "string", "default": "auto"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch_extract",
        "description": "SSRF-safe webpage fetch (Crawl4AI or urllib) returning clean text, untrusted boundary, prompt-injection signals, and media/links.",
        "inputSchema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "deep_research",
        "description": "Recursive BFS web research (search -> safe fetch -> dedup) with optional compressed JSON/JSONL training dataset export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 6},
                "max_depth": {"type": "integer", "default": 1},
                "max_pages": {"type": "integer", "default": 10},
                "same_domain_only": {"type": "boolean", "default": False},
                "provider": {"type": "string", "default": "auto"},
                "output_dir": {"type": "string"},
                "chunk_size": {"type": "integer", "default": 800},
                "overlap": {"type": "integer", "default": 120},
                "compress": {"type": "boolean", "default": True},
                "workers": {"type": "integer", "default": 6},
            },
            "required": ["query"],
        },
    },
    {
        "name": "mat_than_analyze_image",
        "description": "Run Mắt Thần vision engine: dHash, palette, UI boxes, WebP Set-of-Marks overlay, optional Ollama VLM (keep_alive=0).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "som_output_path": {"type": "string"},
                "use_vlm": {"type": "boolean", "default": False},
                "vlm_prompt": {"type": "string"},
                "max_dim": {"type": "integer", "default": 1024},
            },
            "required": ["image_path"],
        },
    },
    {
        "name": "playwright_capture_target",
        "description": "SSRF-guarded ephemeral Playwright capture: intercept media/APIs, extract DOM text, and render WebP SoM overlay.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "output_dir": {"type": "string"},
                "headless": {"type": "boolean", "default": True},
                "wait_ms": {"type": "integer", "default": 2000},
                "use_vlm": {"type": "boolean", "default": False},
                "max_dim": {"type": "integer", "default": 1280},
            },
            "required": ["url", "output_dir"],
        },
    },
    {
        "name": "harvest_and_chunk_to_json",
        "description": "Harvest local text/image/video, prune duplicates, chunk with overlap, and export compact gzipped JSON/JSONL training datasets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "chunk_size": {"type": "integer", "default": 800},
                "overlap": {"type": "integer", "default": 120},
                "keyframe_interval_sec": {"type": "number", "default": 2.0},
                "max_keyframes": {"type": "integer", "default": 12},
                "max_dim": {"type": "integer", "default": 1024},
                "compress": {"type": "boolean", "default": True},
                "use_vlm": {"type": "boolean", "default": False},
            },
            "required": ["input_path", "output_dir"],
        },
    },
    {
        "name": "run_self_harness",
        "description": "Run self-advancing monotonic evaluation & ratchet optimization with hard security/integrity gates and automatic rollback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "state_path": {"type": "string", "default": "harness_state.json"},
                "iterations": {"type": "integer", "default": 3},
                "corpus_path": {"type": "string"},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": "run_deep_research_agent",
        "description": "Autonomous Deep Research Self-Agent: Plan -> Parallel Safe Research -> Reflect & Quarantine Injections -> Synthesize Cited Report + Compressed Training Dataset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "max_rounds": {"type": "integer", "default": 3},
                "max_pages_per_query": {"type": "integer", "default": 4},
                "max_depth": {"type": "integer", "default": 1},
                "same_domain_only": {"type": "boolean", "default": False},
                "provider": {"type": "string", "default": "auto"},
                "output_dir": {"type": "string"},
                "workers": {"type": "integer"},
                "compress": {"type": "boolean", "default": True},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "rea_ingest_and_chunk",
        "description": "Lawful clean-room REA bridge: extract Python AST/code symbols & REA JSON/MD specs and chunk into compressed JSON/JSONL.gz training datasets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
                "output_dir": {"type": "string"},
                "execute_doctor": {"type": "boolean", "default": False},
                "chunk_size": {"type": "integer"},
                "overlap": {"type": "integer"},
                "compress": {"type": "boolean", "default": True},
            },
            "required": ["target", "output_dir"],
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> Any:
    prof = load_active_profile()
    if name == "health_check":
        return check_environment_health()
    if name == "web_search":
        return web_search(
            query=args["query"],
            max_results=int(args.get("max_results", 8)),
            provider=args.get("provider", "auto"),
        )
    if name == "web_fetch_extract":
        return fetch_url_extract(url=args["url"])
    if name == "deep_research":
        return deep_research(
            query=args["query"],
            max_results=int(args.get("max_results", 6)),
            max_depth=int(args.get("max_depth", 1)),
            max_pages=int(args.get("max_pages", 10)),
            same_domain_only=bool(args.get("same_domain_only", False)),
            provider=args.get("provider", "auto"),
            output_dir=args.get("output_dir"),
            chunk_size=int(args.get("chunk_size", prof["chunk_size"])),
            overlap=int(args.get("overlap", prof["overlap"])),
            compress=bool(args.get("compress", True)),
            workers=int(args.get("workers", prof["workers"])),
        )
    if name == "mat_than_analyze_image":
        return analyze_image_mat_than(
            image_path=args["image_path"],
            som_output_path=args.get("som_output_path"),
            use_vlm=bool(args.get("use_vlm", False)),
            vlm_prompt=args.get("vlm_prompt"),
            max_dim=int(args.get("max_dim", prof["max_dim"])),
        )
    if name == "playwright_capture_target":
        return playwright_capture_target(
            url=args["url"],
            output_dir=args["output_dir"],
            headless=bool(args.get("headless", True)),
            wait_ms=int(args.get("wait_ms", 2000)),
            use_vlm=bool(args.get("use_vlm", False)),
            max_dim=int(args.get("max_dim", 1280)),
        )
    if name == "harvest_and_chunk_to_json":
        work_dir = Path(args["output_dir"]) / "_work"
        bundle = harvest_path(
            input_path=args["input_path"],
            work_dir=work_dir,
            keyframe_interval_sec=float(args.get("keyframe_interval_sec", 2.0)),
            max_keyframes=int(args.get("max_keyframes", 12)),
            use_vlm=bool(args.get("use_vlm", False)),
            max_dim=int(args.get("max_dim", prof["max_dim"])),
            workers=prof["workers"],
        )
        dataset = build_training_datasets(
            harvest_bundle=bundle,
            output_dir=args["output_dir"],
            chunk_size=int(args.get("chunk_size", prof["chunk_size"])),
            overlap=int(args.get("overlap", prof["overlap"])),
            dedup_hamming=prof["dedup_hamming"],
            compress=bool(args.get("compress", True)),
        )
        return {"harvest_summary": {k: v for k, v in bundle.items() if k != "records"}, "dataset": dataset}
    if name == "run_self_harness":
        return run_harness(
            state_path=args.get("state_path", "harness_state.json"),
            iterations=int(args.get("iterations", 3)),
            corpus_path=args.get("corpus_path"),
            seed=args.get("seed"),
        )
    if name == "run_deep_research_agent":
        return run_research_agent(
            goal=args["goal"],
            max_rounds=int(args.get("max_rounds", 3)),
            max_pages_per_query=int(args.get("max_pages_per_query", 4)),
            max_depth=int(args.get("max_depth", 1)),
            same_domain_only=bool(args.get("same_domain_only", False)),
            provider=args.get("provider", "auto"),
            output_dir=args.get("output_dir"),
            workers=int(args["workers"]) if args.get("workers") is not None else None,
            compress=bool(args.get("compress", True)),
        )
    if name == "rea_ingest_and_chunk":
        return rea_ingest_and_chunk(
            target=args["target"],
            output_dir=args["output_dir"],
            execute_doctor=bool(args.get("execute_doctor", False)),
            chunk_size=int(args["chunk_size"]) if args.get("chunk_size") is not None else None,
            overlap=int(args["overlap"]) if args.get("overlap") is not None else None,
            compress=bool(args.get("compress", True)),
        )
    raise ValueError(f"Unknown tool: {name}")


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO},
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            data = _dispatch_tool(params.get("name", ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
