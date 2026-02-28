"""
Traditional Vector RAG pipeline for comparison with PageIndex's vectorless approach.

Chunks a PDF, embeds with OpenAI, retrieves via cosine similarity, generates an answer.

Usage:
    python3 scripts/vector_rag.py --pdf ./data/86706.pdf --query "What are the penalties?"
    python3 scripts/vector_rag.py --pdf ./data/86706.pdf --query "What are the penalties?" --json
"""

import argparse
import json
import math
import os
import sys
import time

from dotenv import load_dotenv
load_dotenv()

import openai
import tiktoken
import PyPDF2

API_KEY = os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")
client = openai.OpenAI(api_key=API_KEY)

EMBEDDING_MODEL = "text-embedding-3-small"


def extract_full_text(pdf_path):
    """Extract all text from a PDF, returning list of (page_num, text) tuples."""
    pages = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i + 1, text))
    return pages


def chunk_text(pages, chunk_size=500, overlap=100):
    """Split page text into token-based chunks with overlap.

    Returns list of dicts: {text, page_start, page_end, token_count}.
    """
    enc = tiktoken.encoding_for_model("gpt-4o")
    # Concatenate all text with page markers
    all_tokens = []
    token_to_page = []
    for page_num, text in pages:
        tokens = enc.encode(text)
        all_tokens.extend(tokens)
        token_to_page.extend([page_num] * len(tokens))

    chunks = []
    start = 0
    while start < len(all_tokens):
        end = min(start + chunk_size, len(all_tokens))
        chunk_tokens = all_tokens[start:end]
        chunk_pages = token_to_page[start:end]
        chunks.append({
            "text": enc.decode(chunk_tokens),
            "page_start": chunk_pages[0],
            "page_end": chunk_pages[-1],
            "token_count": len(chunk_tokens),
        })
        if end >= len(all_tokens):
            break
        start += chunk_size - overlap

    return chunks


def cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two vectors (pure Python)."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def embed_texts(texts, batch_size=100):
    """Embed a list of texts using OpenAI embeddings API. Returns (embeddings, usage)."""
    all_embeddings = []
    total_tokens = 0
    api_calls = 0

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        api_calls += 1
        total_tokens += response.usage.total_tokens
        for item in response.data:
            all_embeddings.append(item.embedding)

    return all_embeddings, {"tokens": total_tokens, "api_calls": api_calls}


def retrieve_chunks(query, chunks, chunk_embeddings, top_k=5):
    """Embed the query, rank chunks by cosine similarity, return top_k."""
    query_embeddings, query_usage = embed_texts([query])
    query_vec = query_embeddings[0]

    scored = []
    for i, emb in enumerate(chunk_embeddings):
        score = cosine_similarity(query_vec, emb)
        scored.append((score, i))

    scored.sort(reverse=True)
    top = scored[:top_k]

    retrieved = []
    for score, idx in top:
        chunk = chunks[idx].copy()
        chunk["similarity_score"] = round(score, 4)
        retrieved.append(chunk)

    return retrieved, query_usage


def generate_answer(query, context, model="gpt-4o"):
    """Generate answer from retrieved context. Returns (answer, usage)."""
    prompt = f"""Answer the question based on the provided context.
If the context doesn't contain enough information, say so.

Question: {query}

Context:
{context}

Provide a clear, concise answer based only on the context provided."""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    answer = response.choices[0].message.content.strip()
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return answer, usage


def vector_rag_pipeline(query, pdf_path, model="gpt-4o", chunk_size=500,
                        overlap=100, top_k=5):
    """Full vector RAG pipeline with metrics.

    Returns dict with answer, retrieved chunks, and detailed metrics.
    """
    total_start = time.time()

    # Step 1: Extract text
    pages = extract_full_text(pdf_path)

    # Step 2: Chunk
    chunks = chunk_text(pages, chunk_size=chunk_size, overlap=overlap)
    chunk_texts = [c["text"] for c in chunks]

    # Step 3: Embed all chunks
    retrieval_start = time.time()
    chunk_embeddings, embed_usage = embed_texts(chunk_texts)

    # Step 4: Retrieve relevant chunks
    retrieved, query_embed_usage = retrieve_chunks(
        query, chunks, chunk_embeddings, top_k=top_k
    )
    retrieval_time = time.time() - retrieval_start

    # Step 5: Generate answer
    generation_start = time.time()
    context = "\n\n".join(
        f"[Pages {c['page_start']}-{c['page_end']}]\n{c['text']}"
        for c in retrieved
    )
    answer, gen_usage = generate_answer(query, context, model)
    generation_time = time.time() - generation_start

    total_time = time.time() - total_start

    return {
        "answer": answer,
        "retrieved_chunks": [
            {
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "similarity_score": c["similarity_score"],
                "text_preview": c["text"][:200] + "..." if len(c["text"]) > 200 else c["text"],
            }
            for c in retrieved
        ],
        "metrics": {
            "total_time": round(total_time, 2),
            "retrieval_time": round(retrieval_time, 2),
            "generation_time": round(generation_time, 2),
            "total_chunks": len(chunks),
            "retrieved_chunks": len(retrieved),
            "embedding_tokens": embed_usage["tokens"] + query_embed_usage["tokens"],
            "generation_tokens": gen_usage["total_tokens"],
            "total_tokens": (embed_usage["tokens"] + query_embed_usage["tokens"]
                            + gen_usage["total_tokens"]),
            "llm_calls": 1,
            "embedding_calls": embed_usage["api_calls"] + query_embed_usage["api_calls"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Traditional Vector RAG pipeline")
    parser.add_argument("--pdf", required=True, help="Path to source PDF")
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model (default: gpt-4o)")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=100, help="Chunk overlap in tokens")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--json", action="store_true", dest="json_output",
                        help="Output as JSON (for machine consumption)")
    args = parser.parse_args()

    result = vector_rag_pipeline(
        query=args.query,
        pdf_path=args.pdf,
        model=args.model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        top_k=args.top_k,
    )

    if args.json_output:
        print(json.dumps(result, indent=2))
    else:
        print(f"\n{'='*60}")
        print(f"Vector RAG — Query: {args.query}")
        print(f"{'='*60}")
        print(f"\nRetrieved {result['metrics']['retrieved_chunks']} chunks "
              f"(from {result['metrics']['total_chunks']} total):")
        for i, chunk in enumerate(result["retrieved_chunks"], 1):
            print(f"  {i}. Pages {chunk['page_start']}-{chunk['page_end']} "
                  f"(score: {chunk['similarity_score']})")
        print(f"\nAnswer:\n{result['answer']}")
        m = result["metrics"]
        print(f"\n--- Metrics ---")
        print(f"Total time:       {m['total_time']}s")
        print(f"Retrieval time:   {m['retrieval_time']}s")
        print(f"Generation time:  {m['generation_time']}s")
        print(f"Embedding tokens: {m['embedding_tokens']}")
        print(f"Generation tokens:{m['generation_tokens']}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
