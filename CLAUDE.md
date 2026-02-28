# PageIndex - CLAUDE.md

## What is this project?

PageIndex is a **vectorless, reasoning-based RAG** framework by Vectify AI. It builds hierarchical tree indexes (like a table of contents) from documents and uses LLMs to reason over them for retrieval — no vector DB or chunking needed.

## Quick Reference

### Build & Run

```bash
# Install dependencies
pip3 install --upgrade -r requirements.txt

# Set API key (create .env in project root)
echo "CHATGPT_API_KEY=your_openai_key_here" > .env

# Process a PDF
python3 run_pageindex.py --pdf_path /path/to/document.pdf

# Process a Markdown file
python3 run_pageindex.py --md_path /path/to/document.md
```

Output goes to `./results/{doc_name}_structure.json`.

### Programmatic Usage

```python
from pageindex import page_index

result = page_index(
    doc="path/to/doc.pdf",
    model="gpt-4o-2024-11-20",
    if_add_node_id="yes",
    if_add_node_summary="yes"
)
```

### Tests

There are no automated tests (no pytest). The `tests/` directory contains sample PDFs and pre-generated JSON results for manual verification.

## Architecture

```
run_pageindex.py          # CLI entry point
pageindex/
  __init__.py             # Re-exports page_index.* and md_to_tree
  page_index.py           # Core PDF processing pipeline (~1143 lines)
  page_index_md.py        # Markdown processing pipeline (~338 lines)
  utils.py                # OpenAI API wrappers, PDF parsing, tree utils (~712 lines)
  config.yaml             # Default configuration values
cookbook/                  # Jupyter notebook examples (RAG demos)
tutorials/                # Usage guides (doc-search, tree-search)
tests/
  pdfs/                   # Sample PDF documents
  results/                # Pre-generated tree structure JSON files
```

### Data Flow (PDF)

1. `get_page_tokens()` — extract text + token counts per page (PyPDF2/PyMuPDF)
2. `check_toc()` — scan first N pages for table of contents via LLM
3. `meta_processor()` — dispatches to one of three modes:
   - **TOC with page numbers** → transform TOC to JSON, calculate page offset
   - **TOC without page numbers** → transform TOC, scan document to locate sections
   - **No TOC** → LLM generates structure from scratch in token-bounded groups
4. `verify_toc()` — LLM verifies each section→page mapping concurrently
5. Self-correction if accuracy >= 60%; fallback to simpler mode if < 60%
6. `process_large_node_recursively()` — subdivide nodes exceeding size thresholds
7. Post-processing — add node IDs, summaries (async), doc description

### Key Design Patterns

- **Fallback cascade**: TOC with pages → TOC without pages → no TOC
- **LLM-as-judge verification**: each mapping verified, then self-corrected
- **Async concurrency**: `asyncio.gather()` for parallel LLM calls
- **Recursive tree building**: large leaf nodes subdivided automatically

## Configuration

Defaults in `pageindex/config.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `model` | `gpt-4o-2024-11-20` | OpenAI model |
| `toc_check_page_num` | `20` | Pages to scan for TOC |
| `max_page_num_each_node` | `10` | Max pages per leaf node |
| `max_token_num_each_node` | `20000` | Max tokens per leaf node |
| `if_add_node_id` | `yes` | Assign sequential node IDs |
| `if_add_node_summary` | `yes` | Generate LLM summaries |
| `if_add_doc_description` | `no` | Generate doc description |
| `if_add_node_text` | `no` | Include raw text in output |

## Key Files

- `pageindex/page_index.py` — The core engine. Key functions: `page_index()` (public API), `page_index_main()` (orchestrator), `tree_parser()`, `meta_processor()`, `verify_toc()`, `fix_incorrect_toc_with_retries()`
- `pageindex/page_index_md.py` — Markdown pipeline. Key function: `md_to_tree()`
- `pageindex/utils.py` — `ChatGPT_API()`, `ChatGPT_API_async()`, `extract_json()`, `get_page_tokens()`, `ConfigLoader`, `JsonLogger`
- `run_pageindex.py` — CLI with argparse

## Dependencies

- `openai` — LLM API calls (requires `CHATGPT_API_KEY` env var)
- `pymupdf` + `PyPDF2` — PDF text extraction
- `tiktoken` — Token counting
- `python-dotenv` — .env loading
- `pyyaml` — Config parsing

## Code Conventions

- Python 3, async/await for concurrency
- Heavy use of `asyncio.gather()` for parallel LLM calls
- LLM prompts defined inline as f-strings within functions
- JSON output with hierarchical tree structure (title, node_id, start_index, end_index, summary, nodes)
- Environment variable `CHATGPT_API_KEY` (not `OPENAI_API_KEY`)
- No formal test suite — manual verification via sample PDFs
