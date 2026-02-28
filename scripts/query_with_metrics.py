"""
Vectorless RAG pipeline with metrics capture.

Wraps the existing query.py functions and captures timing, token usage, and node info.

Usage:
    python3 scripts/query_with_metrics.py --tree ./results/86706_structure.json --pdf ./data/86706.pdf --query "What are the penalties?"
    python3 scripts/query_with_metrics.py --tree ./results/86706_structure.json --pdf ./data/86706.pdf --query "What are the penalties?" --json
"""

import argparse
import asyncio
import json
import os
import sys
import time

from dotenv import load_dotenv
load_dotenv()

import openai

# Add project root to path so we can import from query.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from query import load_tree, extract_page_text, build_node_map, get_text_for_node

API_KEY = os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")
client = openai.AsyncOpenAI(api_key=API_KEY)


async def tree_search_with_metrics(query, tree_structure, model="gpt-4o"):
    """Tree search that captures response metrics."""
    tree_clean = json.dumps(tree_structure, indent=2, ensure_ascii=False)

    prompt = f"""You are given a question and a tree structure of a document.
Each node contains a node_id, title, page range (start_index/end_index), and a summary.
Your task is to find all nodes that are likely to contain the answer to the question.

Question: {query}

Document tree structure:
{tree_clean}

Reply in the following JSON format:
{{
    "thinking": "<Your reasoning about which nodes are relevant>",
    "node_list": ["node_id_1", "node_id_2"]
}}
Return only valid JSON. No other text."""

    start = time.time()
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    elapsed = time.time() - start

    content = response.choices[0].message.content.strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]

    result = json.loads(content)
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return result, usage, elapsed


async def generate_answer_with_metrics(query, context, model="gpt-4o"):
    """Generate answer and capture response metrics."""
    prompt = f"""Answer the question based on the provided context.
If the context doesn't contain enough information, say so.

Question: {query}

Context:
{context}

Provide a clear, concise answer based only on the context provided."""

    start = time.time()
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    elapsed = time.time() - start

    answer = response.choices[0].message.content.strip()
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return answer, usage, elapsed


async def vectorless_rag_pipeline(query, tree_path, pdf_path, model="gpt-4o"):
    """Full vectorless RAG pipeline with metrics.

    Returns dict with answer, retrieved nodes, reasoning, and detailed metrics.
    """
    total_start = time.time()

    # Load data
    tree_data = load_tree(tree_path)
    pages = extract_page_text(pdf_path)
    structure = tree_data["structure"]

    # Step 1: Tree search (retrieval)
    search_result, search_usage, retrieval_time = await tree_search_with_metrics(
        query, structure, model
    )

    # Step 2: Extract context
    node_map = build_node_map(structure)
    retrieved_nodes = []
    context_parts = []
    for node_id in search_result["node_list"]:
        if node_id in node_map:
            node = node_map[node_id]
            text = get_text_for_node(node, pages)
            context_parts.append(f"## {node['title']}\n{text}")
            retrieved_nodes.append({
                "node_id": node_id,
                "title": node["title"],
                "start_index": node.get("start_index"),
                "end_index": node.get("end_index"),
                "summary": node.get("summary", ""),
            })

    context = "\n\n".join(context_parts)

    # Step 3: Generate answer
    answer, gen_usage, generation_time = await generate_answer_with_metrics(
        query, context, model
    )

    total_time = time.time() - total_start

    total_tokens = search_usage["total_tokens"] + gen_usage["total_tokens"]

    return {
        "answer": answer,
        "reasoning": search_result.get("thinking", ""),
        "retrieved_nodes": retrieved_nodes,
        "metrics": {
            "total_time": round(total_time, 2),
            "retrieval_time": round(retrieval_time, 2),
            "generation_time": round(generation_time, 2),
            "retrieval_tokens": search_usage["total_tokens"],
            "generation_tokens": gen_usage["total_tokens"],
            "total_tokens": total_tokens,
            "embedding_tokens": 0,
            "items_retrieved": len(retrieved_nodes),
            "llm_calls": 2,
            "embedding_calls": 0,
        },
    }


async def async_main():
    parser = argparse.ArgumentParser(description="Vectorless RAG with metrics")
    parser.add_argument("--tree", required=True, help="Path to tree structure JSON")
    parser.add_argument("--pdf", required=True, help="Path to source PDF")
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model (default: gpt-4o)")
    parser.add_argument("--json", action="store_true", dest="json_output",
                        help="Output as JSON (for machine consumption)")
    args = parser.parse_args()

    result = await vectorless_rag_pipeline(
        query=args.query,
        tree_path=args.tree,
        pdf_path=args.pdf,
        model=args.model,
    )

    if args.json_output:
        print(json.dumps(result, indent=2))
    else:
        print(f"\n{'='*60}")
        print(f"Vectorless RAG — Query: {args.query}")
        print(f"{'='*60}")
        print(f"\nReasoning: {result['reasoning']}")
        print(f"\nRetrieved {len(result['retrieved_nodes'])} nodes:")
        for node in result["retrieved_nodes"]:
            print(f"  - [{node['node_id']}] {node['title']} "
                  f"(pages {node['start_index']}-{node['end_index']})")
        print(f"\nAnswer:\n{result['answer']}")
        m = result["metrics"]
        print(f"\n--- Metrics ---")
        print(f"Total time:       {m['total_time']}s")
        print(f"Retrieval time:   {m['retrieval_time']}s")
        print(f"Generation time:  {m['generation_time']}s")
        print(f"Total tokens:     {m['total_tokens']}")
        print(f"LLM calls:        {m['llm_calls']}")
        print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(async_main())
