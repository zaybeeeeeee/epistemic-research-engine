"""Manual CLI entry point for running local epistemic audits."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from epistemic_engine.loader import load_research_file
from epistemic_engine.pipeline import run_epistemic_pipeline
from epistemic_engine.providers import DEFAULT_GEMINI_MODEL, GeminiAuditClient


def _load_dotenv_if_present(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file into os.environ without overriding existing vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def parse_source_spec(spec: str) -> tuple[str, str, str, str]:
    """Parse ``PATH:DOC_ID:SOURCE_TIER[:PARENT_CONTEXT]`` into a 4-tuple."""
    parts = spec.split(":", 3)
    if len(parts) < 3 or not all(p.strip() for p in parts[:3]):
        raise ValueError(
            f"Invalid --source {spec!r}. Expected PATH:DOC_ID:SOURCE_TIER[:PARENT_CONTEXT]"
        )
    path_str = parts[0].strip()
    doc_id = parts[1].strip()
    source_tier = parts[2].strip()
    parent_context = parts[3].strip() if len(parts) == 4 else ""
    return path_str, doc_id, source_tier, parent_context


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epistemic-audit",
        description="Run the 8-stage Rust-verified Epistemic Research Engine against local files.",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Research question or claim to audit strictly against provided sources.",
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="PATH:DOC_ID:TIER[:PARENT_CONTEXT]",
        help="Local .md/.txt/.pdf source specification (repeatable).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of trusted chunks to pass into Stage 4 (default: 4).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        help=f"Gemini model identifier (default: {DEFAULT_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Optional local .env file containing GEMINI_API_KEY (default: .env).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit full structured audit result as formatted JSON.",
    )
    return parser


def _format_human_summary(result: dict[str, Any]) -> str:
    pol = result["policy_result"]
    lines = [
        f"Query:          {result['query']}",
        f"Blocked Noise:  {result['blocked_sources']}",
        f"Retrieved TopK: {[(c['chunk_id'], c['tier'], c['score']) for c in result['retrieved_chunks']]}",
        f"Stage B Called: {result['stage_b_api_called']}",
        f"LLM Original:   {pol['llm_original']}",
        f"Final Guarded:  {pol['final_guarded']}",
        f"Overrides:      {pol['overrides_applied']}",
        "",
        "Claims:",
    ]
    b_map = {b["claim_id"]: b for b in pol["bayesian_claims"]}
    for claim in result["verified_claims"]:
        b_info = b_map.get(claim["claim_id"])
        b_str = (
            f"post={b_info['posterior_prob']:.3f}, conflict={b_info['conflict_index']:.3f}, "
            f"cap={b_info['max_allowed_confidence']}"
            if b_info
            else "post=N/A"
        )
        lines.append(
            f"  [{claim['claim_id']}] {claim['claimed_status']} | "
            f"A={claim['stage_a_all_ok']} | B={claim['stage_b_all_ok']} | {b_str}"
        )
        lines.append(f"      {claim['claim']}")
    lines.append("")
    lines.append(f"Synthesis: {result['audit']['synthesis']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    _load_dotenv_if_present(Path(args.env_file))

    chunks: list[dict[str, Any]] = []
    for raw_spec in args.source:
        filepath, doc_id, source_tier, parent_context = parse_source_spec(raw_spec)
        chunks.extend(load_research_file(filepath, doc_id, source_tier, parent_context))

    try:
        client = GeminiAuditClient(model_id=args.model)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    result = run_epistemic_pipeline(
        query=args.query,
        chunks=chunks,
        client=client,
        top_k=args.top_k,
    )

    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(_format_human_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
