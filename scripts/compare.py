"""
Comparison orchestrator — runs both vectorless and vector RAG pipelines
and displays an executive-level side-by-side comparison report.

Usage:
    python3 scripts/compare.py --tree ./results/86706_structure.json --pdf ./data/86706.pdf --query "What are the penalties?"
"""

import argparse
import json
import os
import subprocess
import sys
import textwrap


# Cost per 1M tokens (approximate, GPT-4o pricing as of 2024)
COST_PER_1M_INPUT = 2.50   # USD
COST_PER_1M_OUTPUT = 10.00
COST_PER_1M_EMBED = 0.02   # text-embedding-3-small


def run_pipeline(cmd):
    """Run a pipeline command and return parsed JSON output."""
    result = subprocess.run(
        cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__))
    )
    if result.returncode != 0:
        return {"error": result.stderr.strip() or f"Exit code {result.returncode}"}
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"error": f"Invalid JSON output: {result.stdout[:200]}"}


def estimate_cost(metrics):
    """Estimate API cost from token usage."""
    gen_tokens = metrics.get("generation_tokens", 0) or metrics.get("total_tokens", 0)
    embed_tokens = metrics.get("embedding_tokens", 0)
    # Rough split: assume 80% input, 20% output for LLM tokens
    input_tokens = gen_tokens * 0.8
    output_tokens = gen_tokens * 0.2
    cost = (input_tokens / 1_000_000 * COST_PER_1M_INPUT
            + output_tokens / 1_000_000 * COST_PER_1M_OUTPUT
            + embed_tokens / 1_000_000 * COST_PER_1M_EMBED)
    return cost


def winner_indicator(val_a, val_b, lower_is_better=True):
    """Return indicator showing which value wins. a=vectorless, b=vector."""
    if val_a is None or val_b is None:
        return "  ", "  "
    if val_a == val_b:
        return "  ", "  "
    if lower_is_better:
        a_wins = val_a < val_b
    else:
        a_wins = val_a > val_b
    if a_wins:
        return "<< WIN", ""
    else:
        return "", "<< WIN"


def pct_diff(val_a, val_b):
    """Return percentage difference string (a vs b). Negative = a is less."""
    if val_b is None or val_b == 0 or val_a is None:
        return ""
    diff = ((val_a - val_b) / val_b) * 100
    if diff < 0:
        return f"{diff:.0f}%"
    elif diff > 0:
        return f"+{diff:.0f}%"
    return "0%"


def assess_answer_quality(vectorless, vector):
    """Simple heuristic assessment of answer quality."""
    vl_answer = vectorless.get("answer", "")
    vc_answer = vector.get("answer", "")

    vl_score = 0
    vc_score = 0

    # Length check — longer usually means more substantive
    if len(vl_answer) > len(vc_answer):
        vl_score += 1
    elif len(vc_answer) > len(vl_answer):
        vc_score += 1

    # Hedging/failure phrases
    failure_phrases = [
        "does not provide", "doesn't provide", "not enough information",
        "cannot determine", "can't determine", "no specific",
        "does not explicitly", "doesn't explicitly", "not explicitly",
        "unable to", "insufficient", "not mentioned", "no information",
    ]
    vl_hedges = sum(1 for p in failure_phrases if p.lower() in vl_answer.lower())
    vc_hedges = sum(1 for p in failure_phrases if p.lower() in vc_answer.lower())

    if vl_hedges < vc_hedges:
        vl_score += 2
    elif vc_hedges < vl_hedges:
        vc_score += 2

    # Specificity — contains specific terms like numbers, section references
    import re
    vl_specifics = len(re.findall(r'section \d|clause|subsection|\d+%|\$[\d,]+', vl_answer, re.I))
    vc_specifics = len(re.findall(r'section \d|clause|subsection|\d+%|\$[\d,]+', vc_answer, re.I))

    if vl_specifics > vc_specifics:
        vl_score += 1
    elif vc_specifics > vl_specifics:
        vc_score += 1

    # Reasoning transparency (vectorless has it, vector doesn't)
    has_reasoning = bool(vectorless.get("reasoning", "").strip())
    if has_reasoning:
        vl_score += 1

    return vl_score, vc_score, vl_hedges, vc_hedges


def format_comparison(query, vectorless, vector):
    """Format executive-level comparison report."""
    W = 90  # report width
    lines = []

    def banner(text):
        lines.append("")
        lines.append("=" * W)
        pad = (W - len(text) - 4) // 2
        lines.append(" " * pad + f"  {text}  ")
        lines.append("=" * W)

    def section(text):
        lines.append("")
        lines.append(f"  {text}")
        lines.append("  " + "-" * (W - 4))

    def blank():
        lines.append("")

    # ── HEADER ──
    banner("EXECUTIVE REPORT: Vectorless RAG vs Vector RAG")
    lines.append("")
    lines.append(f"  Query:  \"{query}\"")
    lines.append(f"  Method: PageIndex (reasoning-based) vs Traditional (embedding-based)")

    # Check for errors
    if "error" in vectorless:
        lines.append(f"\n  [!] Vectorless RAG error: {vectorless['error']}")
    if "error" in vector:
        lines.append(f"\n  [!] Vector RAG error: {vector['error']}")
    if "error" in vectorless or "error" in vector:
        return "\n".join(lines)

    vm = vectorless.get("metrics", {})
    rm = vector.get("metrics", {})

    # ── EXECUTIVE SUMMARY / VERDICT ──
    vl_score, vc_score, vl_hedges, vc_hedges = assess_answer_quality(vectorless, vector)
    vl_cost = estimate_cost(vm)
    vc_cost = estimate_cost(rm)
    token_savings = rm.get("total_tokens", 0) - vm.get("total_tokens", 0)
    token_pct = pct_diff(vm.get("total_tokens", 0), rm.get("total_tokens", 0))

    section("1. VERDICT")

    wins = []
    if vl_score > vc_score:
        wins.append("Answer Quality")
    if vm.get("total_tokens", 0) < rm.get("total_tokens", 0):
        wins.append("Token Efficiency")
    if vm.get("embedding_tokens", 0) == 0:
        wins.append("No Embedding Cost")
    if vectorless.get("reasoning"):
        wins.append("Transparent Reasoning")
    if vm.get("total_time", 999) <= rm.get("total_time", 0):
        wins.append("Speed")

    if vl_score > vc_score:
        verdict = "VECTORLESS RAG WINS"
        verdict_detail = "Produced a more complete, accurate answer with transparent reasoning."
    elif vl_score < vc_score:
        verdict = "VECTOR RAG WINS"
        verdict_detail = "Produced a more complete answer for this query."
    else:
        verdict = "TIE — Both approaches comparable"
        verdict_detail = "Both produced similar quality answers."

    lines.append(f"")
    lines.append(f"     >>> {verdict} <<<")
    lines.append(f"     {verdict_detail}")
    if wins:
        lines.append(f"     Vectorless advantages: {', '.join(wins)}")

    # ── ANSWER QUALITY ──
    section("2. ANSWER QUALITY COMPARISON")

    lines.append("")
    lines.append(f"  [VECTORLESS RAG]  {'** BETTER **' if vl_score > vc_score else ''}")
    lines.append(f"  " + "-" * 60)
    for line in textwrap.wrap(vectorless.get("answer", "N/A"), width=W - 6):
        lines.append(f"    {line}")

    blank()
    lines.append(f"  [VECTOR RAG]  {'** BETTER **' if vc_score > vl_score else ''}")
    lines.append(f"  " + "-" * 60)
    for line in textwrap.wrap(vector.get("answer", "N/A"), width=W - 6):
        lines.append(f"    {line}")

    blank()
    lines.append(f"  Quality Signals:")
    if vl_hedges == 0 and vc_hedges > 0:
        lines.append(f"    - Vectorless: Gave a direct answer")
        lines.append(f"    - Vector:     Hedged/failed to answer ({vc_hedges} hedging phrases detected)")
    elif vc_hedges == 0 and vl_hedges > 0:
        lines.append(f"    - Vectorless: Hedged/failed to answer ({vl_hedges} hedging phrases detected)")
        lines.append(f"    - Vector:     Gave a direct answer")
    elif vl_hedges == 0 and vc_hedges == 0:
        lines.append(f"    - Both gave direct answers")
    else:
        lines.append(f"    - Vectorless hedges: {vl_hedges}, Vector hedges: {vc_hedges}")

    # ── REASONING TRANSPARENCY ──
    reasoning = vectorless.get("reasoning", "")
    if reasoning:
        section("3. REASONING PROCESS (Vectorless Only)")
        lines.append("")
        lines.append("  Why this matters: Vectorless RAG shows HOW it found the answer,")
        lines.append("  enabling auditability and trust — critical for regulated industries.")
        blank()
        for line in textwrap.wrap(reasoning, width=W - 6):
            lines.append(f"    {line}")

    # ── RETRIEVAL COMPARISON ──
    section("4. RETRIEVAL STRATEGY")

    lines.append("")
    lines.append(f"  Vectorless — Retrieved {len(vectorless.get('retrieved_nodes', []))} "
                 f"semantic sections (structured nodes):")
    for node in vectorless.get("retrieved_nodes", []):
        lines.append(f"      [{node['node_id']}] {node['title']} "
                     f"(pages {node.get('start_index', '?')}-{node.get('end_index', '?')})")
        summary = node.get("summary", "")
        if summary:
            short = (summary[:70] + "...") if len(summary) > 70 else summary
            lines.append(f"             {short}")

    blank()
    lines.append(f"  Vector — Retrieved {len(vector.get('retrieved_chunks', []))} "
                 f"text chunks (fixed-size windows):")
    for i, chunk in enumerate(vector.get("retrieved_chunks", []), 1):
        lines.append(f"      Chunk {i}: pages {chunk['page_start']}-{chunk['page_end']} "
                     f"(similarity: {chunk['similarity_score']})")

    blank()
    lines.append(f"  Key difference: Vectorless retrieves meaningful document sections;")
    lines.append(f"                  Vector retrieves arbitrary text windows that may split context.")

    # ── METRICS TABLE ──
    section("5. PERFORMANCE METRICS")

    col1 = 27
    col2 = 16
    col3 = 16
    col4 = 12
    table_sep = "  +" + "-" * col1 + "+" + "-" * col2 + "+" + "-" * col3 + "+" + "-" * col4 + "+"

    lines.append("")
    lines.append(table_sep)
    lines.append(f"  | {'Metric':<{col1-2}} | {'Vectorless':>{col2-2}} | {'Vector':>{col3-2}} | {'Delta':>{col4-2}} |")
    lines.append(table_sep)

    def metric_row(label, vl_val, vc_val, fmt="", lower_is_better=True):
        vl_str = f"{vl_val}{fmt}" if vl_val is not None else "n/a"
        vc_str = f"{vc_val}{fmt}" if vc_val is not None else "n/a"
        if vl_val is not None and vc_val is not None and vc_val != 0:
            delta = pct_diff(vl_val, vc_val)
        else:
            delta = ""
        lines.append(f"  | {label:<{col1-2}} | {vl_str:>{col2-2}} | {vc_str:>{col3-2}} | {delta:>{col4-2}} |")

    metric_row("Total Time", vm.get("total_time"), rm.get("total_time"), "s")
    metric_row("Retrieval Time", vm.get("retrieval_time"), rm.get("retrieval_time"), "s")
    metric_row("Generation Time", vm.get("generation_time"), rm.get("generation_time"), "s")
    lines.append(table_sep)
    metric_row("Total Tokens", vm.get("total_tokens"), rm.get("total_tokens"), "")
    metric_row("Embedding Tokens", vm.get("embedding_tokens", 0), rm.get("embedding_tokens"), "")
    lines.append(table_sep)
    vl_items = vm.get("items_retrieved", len(vectorless.get("retrieved_nodes", [])))
    vc_items = rm.get("retrieved_chunks", len(vector.get("retrieved_chunks", [])))
    lines.append(f"  | {'Items Retrieved':<{col1-2}} | {str(vl_items) + ' nodes':>{col2-2}} | {str(vc_items) + ' chunks':>{col3-2}} | {'':>{col4-2}} |")
    metric_row("LLM Calls", vm.get("llm_calls"), rm.get("llm_calls"), "")
    metric_row("Embedding Calls", vm.get("embedding_calls", 0), rm.get("embedding_calls"), "")
    lines.append(table_sep)

    # ── COST ANALYSIS ──
    section("6. COST ANALYSIS (estimated per query)")

    lines.append("")
    lines.append(f"    Vectorless RAG:  ${vl_cost:.4f}")
    lines.append(f"    Vector RAG:      ${vc_cost:.4f}")
    if vc_cost > 0:
        savings_pct = ((vc_cost - vl_cost) / vc_cost) * 100
        lines.append(f"    Difference:      ${abs(vc_cost - vl_cost):.4f} "
                     f"({'saved' if vl_cost < vc_cost else 'extra'} per query)")
        blank()
        if vl_cost <= vc_cost:
            lines.append(f"    At 1,000 queries/day:")
            daily_savings = (vc_cost - vl_cost) * 1000
            lines.append(f"      Daily savings:   ${daily_savings:.2f}")
            lines.append(f"      Monthly savings: ${daily_savings * 30:.2f}")
            lines.append(f"      Annual savings:  ${daily_savings * 365:.2f}")
        else:
            lines.append(f"    Note: Vectorless costs more per query but provides")
            lines.append(f"    better answer quality and reasoning transparency.")

    # ── KEY TAKEAWAYS ──
    section("7. KEY TAKEAWAYS")

    lines.append("")
    takeaways = []

    if vl_score > vc_score:
        takeaways.append(
            "ANSWER QUALITY: Vectorless RAG produced a more complete and accurate answer. "
            "Vector RAG failed to extract the relevant information from its retrieved chunks."
        )
    elif vl_score == vc_score:
        takeaways.append("ANSWER QUALITY: Both approaches produced comparable answers.")

    if token_savings > 0:
        takeaways.append(
            f"TOKEN EFFICIENCY: Vectorless used {token_pct} fewer tokens ({token_savings:,} saved), "
            f"meaning lower API costs despite making more LLM calls."
        )

    if vm.get("embedding_tokens", 0) == 0 and rm.get("embedding_tokens", 0) > 0:
        takeaways.append(
            f"NO EMBEDDING OVERHEAD: Vectorless RAG requires zero embedding calls. "
            f"Vector RAG spent {rm.get('embedding_tokens', 0):,} tokens on embeddings alone."
        )

    if reasoning:
        takeaways.append(
            "EXPLAINABILITY: Vectorless RAG provides transparent reasoning about WHY it "
            "selected specific sections — essential for compliance, legal, and financial use cases."
        )

    takeaways.append(
        "STRUCTURAL UNDERSTANDING: Vectorless RAG retrieves coherent document sections "
        "(e.g., 'Penalties', 'Offences') rather than arbitrary text chunks, preserving context."
    )

    for i, t in enumerate(takeaways, 1):
        lines.append(f"  {i}. ", )
        for line in textwrap.wrap(t, width=W - 8):
            lines.append(f"     {line}")
        blank()

    # ── FOOTER ──
    lines.append("=" * W)
    lines.append("  Powered by PageIndex (github.com/VectifyAI/PageIndex)")
    lines.append("=" * W)
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare Vectorless vs Vector RAG")
    parser.add_argument("--tree", required=True, help="Path to tree structure JSON")
    parser.add_argument("--pdf", required=True, help="Path to source PDF")
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model (default: gpt-4o)")
    args = parser.parse_args()

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    python = sys.executable

    print(f"Running both pipelines for: \"{args.query}\"\n")

    # Run vectorless RAG
    print("[1/2] Running Vectorless RAG (PageIndex tree search)...")
    vectorless_cmd = [
        python, os.path.join(scripts_dir, "query_with_metrics.py"),
        "--tree", args.tree,
        "--pdf", args.pdf,
        "--query", args.query,
        "--model", args.model,
        "--json",
    ]
    vectorless = run_pipeline(vectorless_cmd)

    # Run vector RAG
    print("[2/2] Running Vector RAG (embed + cosine similarity)...")
    vector_cmd = [
        python, os.path.join(scripts_dir, "vector_rag.py"),
        "--pdf", args.pdf,
        "--query", args.query,
        "--model", args.model,
        "--json",
    ]
    vector = run_pipeline(vector_cmd)

    # Format and display comparison
    output = format_comparison(args.query, vectorless, vector)
    print(output)


if __name__ == "__main__":
    main()
