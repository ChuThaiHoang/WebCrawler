"""Clean-Room REA (morluto/rea) Bridge & Code/Spec-Aware Dataset Chunker.

- Integrates with external `rea` MCP server (`npx -y rea-agents@latest mcp`) for
  authorized, lawful interoperability and clean-room behavioral analysis.
- Extracts structured symbol maps (Python stdlib `ast` + lightweight outline for
  JS/TS/Go/Rust/Java/C/C++) and ingests REA-exported JSON/Markdown/text reports
  directly into WebCrawler's compressed `.json.gz`/`.jsonl.gz` training pipeline.
- Does NOT decompile/disassemble compiled binaries or bypass DRM; compiled binaries
  receive a clean-room specification workflow and are skipped from raw ingestion.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from webcrawler.harness import load_active_profile
from webcrawler.json_chunker import build_training_datasets
from webcrawler.web_research import append_audit_log

LEGAL_NOTICE = (
    "Lawful authorized analysis and clean-room interoperability only. "
    "Inspect only code/artifacts you own or have explicit permission to study; "
    "do not bypass DRM/access controls or copy proprietary code/assets verbatim."
)

CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".c", ".cpp", ".h", ".hpp", ".sql"}
DOC_EXTS = {".json", ".jsonl", ".md", ".markdown", ".txt", ".yaml", ".yml", ".toml"}
BINARY_EXTS = {".exe", ".dll", ".so", ".dylib", ".elf", ".bin", ".apk", ".ipa", ".class", ".jar", ".wasm"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".mypy_cache", ".pytest_cache"}

_GENERIC_SYM_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:pub\s+)?(?:fn|func|function|class|struct|interface|type|enum)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)


def check_rea_status() -> dict[str, Any]:
    """Check whether `rea` CLI or `npx` (for `rea-agents@latest mcp`) is available."""
    rea_bin = shutil.which("rea")
    npx_bin = shutil.which("npx")
    return {
        "rea_cli": rea_bin,
        "npx": npx_bin,
        "available": bool(rea_bin or npx_bin),
        "mcp_command": ["npx", "-y", "rea-agents@latest", "mcp"],
        "install_hint": "npm install --global rea-agents (https://github.com/morluto/rea)",
    }


def _extract_python_structure(source: str, rel_path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse Python AST into symbol metadata and symbol-aligned text records."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"path": rel_path, "language": "python", "parse_error": True}, []

    lines = source.splitlines()
    imports: list[str] = []
    symbols: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = max(1, node.lineno)
            end = max(start, getattr(node, "end_lineno", start))
            snippet = "\n".join(lines[start - 1 : end]).strip()
            doc = (ast.get_docstring(node) or "").strip()
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            methods = (
                [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if isinstance(node, ast.ClassDef)
                else []
            )
            args = (
                [a.arg for a in node.args.args]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                else []
            )
            sym = {
                "kind": kind,
                "name": node.name,
                "lines": [start, end],
                "args": args,
                "methods": methods,
                "doc": doc[:240],
            }
            symbols.append(sym)
            header = f"# {rel_path} :: {kind} {node.name} (L{start}-L{end})\n"
            records.append(
                {
                    "modality": "text",
                    "source": f"{rel_path}::{node.name}",
                    "content": header + snippet,
                    "metadata": {"language": "python", "symbol": sym, "injection_signals": []},
                }
            )

    summary = {
        "path": rel_path,
        "language": "python",
        "imports": sorted(set(imports)),
        "symbols": symbols,
    }
    return summary, records


def _extract_generic_structure(source: str, rel_path: str, suffix: str) -> dict[str, Any]:
    names = sorted(set(_GENERIC_SYM_RE.findall(source)))[:120]
    return {"path": rel_path, "language": suffix.lstrip("."), "symbols": names}


def _run_rea_doctor() -> dict[str, Any]:
    if not shutil.which("rea"):
        return {
            "skipped": True,
            "reason": "rea CLI not installed locally; invoke via MCP (`npx -y rea-agents@latest mcp`).",
        }
    try:
        proc = subprocess.run(["rea", "doctor", "--json"], capture_output=True, text=True, timeout=25, check=False)
        return {"returncode": proc.returncode, "stdout": proc.stdout[:6000], "stderr": proc.stderr[:2000]}
    except subprocess.TimeoutExpired:
        return {"returncode": -2, "error": "rea doctor timed out"}


def rea_ingest_and_chunk(
    target: str,
    output_dir: str | Path,
    *,
    execute_doctor: bool = False,
    chunk_size: int | None = None,
    overlap: int | None = None,
    compress: bool = True,
) -> dict[str, Any]:
    """Build a clean-room REA plan and ingest authorized source code or REA JSON/MD exports into compressed datasets."""
    prof = load_active_profile()
    eff_chunk = chunk_size if chunk_size is not None else prof["chunk_size"]
    eff_overlap = overlap if overlap is not None else prof["overlap"]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    target_path = Path(target)

    records: list[dict[str, Any]] = []
    symbol_index: list[dict[str, Any]] = []
    binary_targets: list[str] = []
    skipped_files: list[str] = []

    if target_path.exists():
        base_dir = target_path if target_path.is_dir() else target_path.parent
        candidates = (
            [target_path]
            if target_path.is_file()
            else sorted(
                p for p in target_path.rglob("*")
                if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(base_dir).parts)
            )
        )
        for fp in candidates:
            rel = str(fp.relative_to(base_dir))
            ext = fp.suffix.lower()
            if ext in BINARY_EXTS:
                binary_targets.append(rel)
                continue
            if ext not in CODE_EXTS and ext not in DOC_EXTS:
                skipped_files.append(rel)
                continue
            raw_text = fp.read_text(encoding="utf-8", errors="replace")
            if not raw_text.strip():
                continue

            if ext == ".py":
                summary, sym_records = _extract_python_structure(raw_text, rel)
                symbol_index.append(summary)
                if sym_records:
                    records.extend(sym_records)
                else:
                    records.append({"modality": "text", "source": rel, "content": raw_text, "metadata": {"language": "python"}})
            elif ext in CODE_EXTS:
                symbol_index.append(_extract_generic_structure(raw_text, rel, ext))
                records.append({"modality": "text", "source": rel, "content": raw_text, "metadata": {"language": ext.lstrip(".")}})
            elif ext == ".json":
                # Pretty-normalize REA JSON exports into readable text chunks for training
                try:
                    parsed = json.loads(raw_text)
                    norm = json.dumps(parsed, ensure_ascii=False, indent=2)
                except json.JSONDecodeError:
                    norm = raw_text
                records.append({"modality": "text", "source": rel, "content": norm, "metadata": {"format": "json"}})
            else:
                records.append({"modality": "text", "source": rel, "content": raw_text, "metadata": {"format": ext.lstrip(".")}})

    blueprint: dict[str, Any] = {
        "target": target,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "legal_notice": LEGAL_NOTICE,
        "rea_status": check_rea_status(),
        "rea_workflow": [
            "1. Verify authorization and run `rea` MCP (`npx -y rea-agents@latest mcp`) on permitted target.",
            "2. Export clean-room behavioral specs, API contracts, and schemas as JSON/Markdown into a local directory.",
            "3. Run `webcrawler rea <exported_dir> --out <dataset_dir>` to extract symbols and chunk into .jsonl.gz datasets.",
        ],
        "files_ingested": len(records),
        "symbols_indexed_files": len(symbol_index),
        "binary_targets_requiring_authorized_rea_mcp": binary_targets,
        "skipped_files": skipped_files,
    }
    if execute_doctor:
        blueprint["rea_doctor"] = _run_rea_doctor()

    blueprint_path = out / "rea_blueprint.json"
    blueprint_path.write_text(json.dumps(blueprint, ensure_ascii=False, indent=2), encoding="utf-8")

    symbols_path: Path | None = None
    if symbol_index:
        symbols_path = out / "code_symbols.json"
        symbols_path.write_text(json.dumps(symbol_index, ensure_ascii=False, indent=2), encoding="utf-8")

    dataset = (
        build_training_datasets(
            {"input_path": target, "total_records": len(records), "records": records},
            output_dir=out,
            chunk_size=eff_chunk,
            overlap=eff_overlap,
            dedup_hamming=prof["dedup_hamming"],
            compress=compress,
        )
        if records
        else None
    )

    append_audit_log(
        "rea_ingest_and_chunk",
        target,
        "ok",
        {"records": len(records), "binaries_skipped": len(binary_targets)},
    )
    return {
        "blueprint_path": str(blueprint_path),
        "symbols_path": str(symbols_path) if symbols_path else None,
        "rea_status": blueprint["rea_status"],
        "files_ingested": len(records),
        "symbols_indexed_files": len(symbol_index),
        "binary_targets_requiring_authorized_rea_mcp": binary_targets,
        "dataset": dataset,
    }
