"""
PageIndex Query Script - Ask questions against a PageIndex tree structure JSON.

Usage:
    python3 query.py --tree ./results/86706_structure.json --pdf ./data/86706.pdf --query "What are the penalties?"
    python3 query.py --tree ./results/86706_structure.json --pdf ./data/86706.pdf   # interactive mode
"""

import argparse
import json
import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

import openai

API_KEY = os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")
client = openai.AsyncOpenAI(api_key=API_KEY)


def load_tree(tree_path):
    with open(tree_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_page_text(pdf_path):
    """Extract text from each page of the PDF. Returns dict {page_number: text}."""
    import PyPDF2
    pages = {}
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            pages[i + 1] = page.extract_text() or ""
    return pages


def build_node_map(structure, node_map=None):
    """Flatten tree into {node_id: node} map."""
    if node_map is None:
        node_map = {}
    for node in structure:
        if "node_id" in node:
            node_map[node["node_id"]] = node
        if "nodes" in node:
            build_node_map(node["nodes"], node_map)
    return node_map


def get_text_for_node(node, pages):
    """Get the raw text for a node from its page range."""
    start = node.get("start_index", 1)
    end = node.get("end_index", start)
    text_parts = []
    for p in range(start, end + 1):
        if p in pages:
            text_parts.append(f"[Page {p}]\n{pages[p]}")
    return "\n\n".join(text_parts)


def tree_to_display(structure, indent=0):
    """Pretty print the tree structure."""
    lines = []
    for node in structure:
        prefix = "  " * indent + "- "
        node_id = node.get("node_id", "?")
        title = node.get("title", "Untitled")
        pages = f"(pages {node.get('start_index', '?')}-{node.get('end_index', '?')})"
        summary = node.get("summary", "")
        summary_short = (summary[:80] + "...") if len(summary) > 80 else summary
        lines.append(f"{prefix}[{node_id}] {title} {pages}")
        if summary_short:
            lines.append(f"  {'  ' * indent}  {summary_short}")
        if "nodes" in node:
            lines.extend(tree_to_display(node["nodes"], indent + 1))
    return lines


async def tree_search(query, tree_structure, model="gpt-4o"):
    """Use LLM to reason over the tree and find relevant nodes."""
    # Remove text fields to keep prompt small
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

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    content = response.choices[0].message.content.strip()

    # Parse JSON from response
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    return json.loads(content)


async def generate_answer(query, context, model="gpt-4o"):
    """Generate answer from retrieved context."""
    prompt = f"""Answer the question based on the provided context.
If the context doesn't contain enough information, say so.

Question: {query}

Context:
{context}

Provide a clear, concise answer based only on the context provided."""

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


async def ask(query, tree_data, pages, model="gpt-4o"):
    """Full pipeline: tree search -> extract context -> generate answer."""
    structure = tree_data["structure"]

    # Step 1: Tree search
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}")

    print("\n[1/3] Searching tree for relevant nodes...")
    search_result = await tree_search(query, structure, model)

    print(f"\nReasoning: {search_result['thinking']}")
    print(f"\nRelevant nodes: {search_result['node_list']}")

    # Step 2: Extract context
    print("\n[2/3] Extracting context from relevant nodes...")
    node_map = build_node_map(structure)
    context_parts = []
    for node_id in search_result["node_list"]:
        if node_id in node_map:
            node = node_map[node_id]
            text = get_text_for_node(node, pages)
            context_parts.append(f"## {node['title']}\n{text}")
            print(f"  - [{node_id}] {node['title']} (pages {node.get('start_index')}-{node.get('end_index')})")

    context = "\n\n".join(context_parts)

    # Step 3: Generate answer
    print("\n[3/3] Generating answer...")
    answer = await generate_answer(query, context, model)

    print(f"\nAnswer:\n{answer}")
    print(f"{'='*60}")
    return answer


async def main():
    parser = argparse.ArgumentParser(description="Query a PageIndex tree structure")
    parser.add_argument("--tree", required=True, help="Path to the tree structure JSON")
    parser.add_argument("--pdf", required=True, help="Path to the source PDF")
    parser.add_argument("--query", type=str, help="Question to ask (omit for interactive mode)")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model (default: gpt-4o)")
    args = parser.parse_args()

    # Load data
    tree_data = load_tree(args.tree)
    pages = extract_page_text(args.pdf)
    print(f"Loaded: {tree_data['doc_name']} ({len(pages)} pages)")

    # Show tree overview
    print("\nDocument Tree:")
    for line in tree_to_display(tree_data["structure"]):
        print(line)

    if args.query:
        # Single query mode
        await ask(args.query, tree_data, pages, args.model)
    else:
        # Interactive mode
        print("\nInteractive mode - type your questions (type 'quit' to exit)\n")
        while True:
            query = input("Question: ").strip()
            if query.lower() in ("quit", "exit", "q"):
                break
            if not query:
                continue
            await ask(query, tree_data, pages, args.model)


if __name__ == "__main__":
    asyncio.run(main())
