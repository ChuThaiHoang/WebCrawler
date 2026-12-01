"""Unified CLI for WebCrawler Privacy-First Deep Research, Mắt Thần Vision & Dataset Toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from webcrawler.agent import run_research_agent
from webcrawler.harness import load_active_profile, run_harness
from webcrawler.json_chunker import build_training_datasets
from webcrawler.multimodal_harvester import harvest_path
from webcrawler.playwright_eye import analyze_image_mat_than, playwright_capture_target
from webcrawler.rea_bridge import rea_ingest_and_chunk
from webcrawler.web_research import check_environment_health, deep_research, fetch_url_extract, web_search


def main() -> None:
    prof = load_active_profile()
    parser = argparse.ArgumentParser(
        prog="webcrawler",
        description="Privacy-First Deep Research + Mắt Thần Vision + Compact JSONL Training Dataset CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check runtime, SearXNG, Crawl4AI, proxy egress, FFmpeg, Ollama status")

    p_search = sub.add_parser("search", help="Internet search via SearXNG/Tavily/Brave/DuckDuckGo")
    p_search.add_argument("query")
    p_search.add_argument("--max", type=int, default=8)
    p_search.add_argument("--provider", default="auto")

    p_fetch = sub.add_parser("fetch", help="SSRF-safe URL fetch + text/media/links extract")
    p_fetch.add_argument("url")

    p_res = sub.add_parser("research", help="Recursive deep research -> optional compressed JSON/JSONL dataset")
    p_res.add_argument("query")
    p_res.add_argument("--max-results", type=int, default=6)
    p_res.add_argument("--depth", type=int, default=1)
    p_res.add_argument("--max-pages", type=int, default=10)
    p_res.add_argument("--same-domain", action="store_true")
    p_res.add_argument("--provider", default="auto")
    p_res.add_argument("--out", default=None, help="Output directory for research_report.json + .jsonl.gz datasets")
    p_res.add_argument("--chunk-size", type=int, default=prof["chunk_size"])
    p_res.add_argument("--overlap", type=int, default=prof["overlap"])
    p_res.add_argument("--workers", type=int, default=prof["workers"])
    p_res.add_argument("--no-compress", action="store_true")

    p_eye = sub.add_parser("eye", help="Run Mắt Thần vision analysis + WebP Set-of-Marks")
    p_eye.add_argument("image_path")
    p_eye.add_argument("--som-out", default=None)
    p_eye.add_argument("--max-dim", type=int, default=prof["max_dim"])
    p_eye.add_argument("--vlm", action="store_true")

    p_pw = sub.add_parser("capture", help="SSRF-safe ephemeral Playwright capture + Mắt Thần")
    p_pw.add_argument("url")
    p_pw.add_argument("--out", required=True)
    p_pw.add_argument("--headed", action="store_true")
    p_pw.add_argument("--max-dim", type=int, default=1280)
    p_pw.add_argument("--vlm", action="store_true")

    p_harv = sub.add_parser("harvest", help="Harvest local text/image/video -> chunk -> compact JSON/JSONL(.gz)")
    p_harv.add_argument("input_path")
    p_harv.add_argument("--out", required=True)
    p_harv.add_argument("--chunk-size", type=int, default=prof["chunk_size"])
    p_harv.add_argument("--overlap", type=int, default=prof["overlap"])
    p_harv.add_argument("--interval", type=float, default=2.0)
    p_harv.add_argument("--max-frames", type=int, default=12)
    p_harv.add_argument("--max-dim", type=int, default=prof["max_dim"])
    p_harv.add_argument("--workers", type=int, default=prof["workers"])
    p_harv.add_argument("--no-compress", action="store_true")
    p_harv.add_argument("--vlm", action="store_true")

    p_har = sub.add_parser("harness", help="Run self-advancing monotonic evaluation & ratchet optimization")
    p_har.add_argument("--state", default="harness_state.json", help="Path to persisted harness_state.json")
    p_har.add_argument("--iterations", type=int, default=3)
    p_har.add_argument("--corpus", default=None, help="Optional local corpus directory to benchmark")
    p_har.add_argument("--seed", type=int, default=None)

    p_ag = sub.add_parser("agent", help="Run autonomous Deep Research Self-Agent (Plan -> Research -> Reflect -> Report + Dataset)")
    p_ag.add_argument("goal")
    p_ag.add_argument("--rounds", type=int, default=3)
    p_ag.add_argument("--max-pages", type=int, default=4, help="Max pages per search query")
    p_ag.add_argument("--depth", type=int, default=1)
    p_ag.add_argument("--same-domain", action="store_true")
    p_ag.add_argument("--provider", default="auto")
    p_ag.add_argument("--out", default=None, help="Output directory for final_report.md, agent_trace.json & .jsonl.gz")
    p_ag.add_argument("--workers", type=int, default=prof["workers"])
    p_ag.add_argument("--no-compress", action="store_true")

    p_rea = sub.add_parser("rea", help="Clean-room REA blueprint + code/spec AST extraction & dataset chunking")
    p_rea.add_argument("target", help="Authorized source directory/file, REA JSON/MD export dir, or target spec")
    p_rea.add_argument("--out", required=True, help="Output directory for rea_blueprint.json, code_symbols.json & .jsonl.gz")
    p_rea.add_argument("--execute-doctor", action="store_true", help="Run read-only `rea doctor --json` if installed")
    p_rea.add_argument("--chunk-size", type=int, default=prof["chunk_size"])
    p_rea.add_argument("--overlap", type=int, default=prof["overlap"])
    p_rea.add_argument("--no-compress", action="store_true")

    args = parser.parse_args()

    if args.command == "doctor":
        res = check_environment_health()
    elif args.command == "search":
        res = web_search(args.query, max_results=args.max, provider=args.provider)
    elif args.command == "fetch":
        res = fetch_url_extract(args.url)
    elif args.command == "research":
        res = deep_research(
            query=args.query,
            max_results=args.max_results,
            max_depth=args.depth,
            max_pages=args.max_pages,
            same_domain_only=args.same_domain,
            provider=args.provider,
            output_dir=args.out,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            compress=not args.no_compress,
            workers=args.workers,
        )
    elif args.command == "eye":
        res = analyze_image_mat_than(
            args.image_path, som_output_path=args.som_out, use_vlm=args.vlm, max_dim=args.max_dim
        )
    elif args.command == "capture":
        res = playwright_capture_target(
            args.url, output_dir=args.out, headless=not args.headed, use_vlm=args.vlm, max_dim=args.max_dim
        )
    elif args.command == "harvest":
        bundle = harvest_path(
            args.input_path,
            work_dir=Path(args.out) / "_work",
            keyframe_interval_sec=args.interval,
            max_keyframes=args.max_frames,
            use_vlm=args.vlm,
            max_dim=args.max_dim,
            workers=args.workers,
        )
        ds = build_training_datasets(
            bundle,
            output_dir=args.out,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            dedup_hamming=prof["dedup_hamming"],
            compress=not args.no_compress,
        )
        res = {"harvest": {k: v for k, v in bundle.items() if k != "records"}, "dataset": ds}
    elif args.command == "harness":
        res = run_harness(
            state_path=args.state,
            iterations=args.iterations,
            corpus_path=args.corpus,
            seed=args.seed,
        )
    elif args.command == "agent":
        res = run_research_agent(
            goal=args.goal,
            max_rounds=args.rounds,
            max_pages_per_query=args.max_pages,
            max_depth=args.depth,
            same_domain_only=args.same_domain,
            provider=args.provider,
            output_dir=args.out,
            workers=args.workers,
            compress=not args.no_compress,
        )
    elif args.command == "rea":
        res = rea_ingest_and_chunk(
            target=args.target,
            output_dir=args.out,
            execute_doctor=args.execute_doctor,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            compress=not args.no_compress,
        )
    else:
        raise SystemExit(1)

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
