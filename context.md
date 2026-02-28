# PageIndex — Full Context Guide

## Overview

**PageIndex** is a vectorless, reasoning-based Retrieval-Augmented Generation (RAG) framework developed by [Vectify AI](https://vectify.ai). Instead of traditional vector similarity search, it builds a **hierarchical tree index** (like a table of contents) from documents and uses LLMs to **reason** over the tree for retrieval.

**Key thesis**: Similarity != Relevance. True retrieval requires reasoning, not just embedding proximity.

**Powered by this framework**: Mafin 2.5 achieved **98.7% accuracy** on FinanceBench, outperforming vector-based RAG.

---

## How It Works (Two Phases)

### Phase 1: Tree Structure Generation (Indexing) — This Repo

Takes a PDF (or Markdown) document and produces a JSON tree structure:

```
PDF/Markdown → TOC Detection → Structure Extraction → Verification → Self-Correction → Tree Output
```

The output JSON looks like:
```json
{
  "doc_name": "example.pdf",
  "doc_description": "A report about...",
  "structure": [
    {
      "title": "Section Name",
      "node_id": "0000",
      "start_index": 1,
      "end_index": 5,
      "summary": "This section covers...",
      "nodes": [
        {
          "title": "Subsection",
          "node_id": "0001",
          "start_index": 2,
          "end_index": 5,
          "summary": "..."
        }
      ]
    }
  ]
}
```

### Phase 2: Reasoning-Based Retrieval (Tree Search) — Cookbooks / Commercial API

Given a user query + the tree structure:
1. LLM reasons over the tree to identify relevant nodes
2. Extract text/images from identified nodes
3. LLM generates answer from extracted context

This phase is demonstrated in `cookbook/` notebooks but is not a standalone module in the open-source code.

---

## How to Use This Repo

### Prerequisites

- Python 3
- An OpenAI API key (GPT-4o recommended)

### Setup

```bash
# 1. Clone and enter the repo
cd PageIndex

# 2. Install dependencies
pip3 install --upgrade -r requirements.txt

# 3. Create .env file with your OpenAI API key
echo "CHATGPT_API_KEY=your_openai_key_here" > .env
```

### Generate a Tree Structure from a PDF

```bash
python3 run_pageindex.py --pdf_path /path/to/your/document.pdf
```

**Optional flags:**
```
--model                  OpenAI model (default: gpt-4o-2024-11-20)
--toc-check-pages        Pages to scan for TOC (default: 20)
--max-pages-per-node     Max pages per leaf node (default: 10)
--max-tokens-per-node    Max tokens per leaf node (default: 20000)
--if-add-node-id         Add node IDs (yes/no, default: yes)
--if-add-node-summary    Add summaries (yes/no, default: yes)
--if-add-doc-description Add doc description (yes/no, default: no)
--if-add-node-text       Include raw text (yes/no, default: no)
```

### Generate a Tree Structure from Markdown

```bash
python3 run_pageindex.py --md_path /path/to/your/document.md
```

**Additional Markdown flags:**
```
--if-thinning            Merge small nodes (yes/no, default: no)
--thinning-threshold     Min token threshold for thinning (default: 5000)
--summary-token-threshold Token threshold for summaries (default: 200)
```

### Use Programmatically (Python API)

```python
from pageindex import page_index

# Basic usage
result = page_index(doc="path/to/doc.pdf")

# With options
result = page_index(
    doc="path/to/doc.pdf",
    model="gpt-4o-2024-11-20",
    if_add_node_id="yes",
    if_add_node_summary="yes",
    if_add_doc_description="yes"
)

# result = {"doc_name": "...", "structure": [...]}
```

For Markdown:
```python
import asyncio
from pageindex import md_to_tree

result = asyncio.run(md_to_tree(
    md_path="path/to/doc.md",
    if_thinning=False,
    if_add_node_summary="yes",
    model="gpt-4o-2024-11-20"
))
```

### Output

Results are saved as JSON to `./results/{doc_name}_structure.json`.

---

## Project Structure

```
PageIndex/
├── run_pageindex.py             # CLI entry point (argparse)
├── requirements.txt             # Python dependencies
├── .env                         # Your OpenAI API key (create this)
├── pageindex/                   # Core package
│   ├── __init__.py              # Exports page_index.* and md_to_tree
│   ├── page_index.py            # PDF → tree pipeline (1143 lines)
│   ├── page_index_md.py         # Markdown → tree pipeline (338 lines)
│   ├── utils.py                 # API wrappers, PDF parsing, tree utils (712 lines)
│   └── config.yaml              # Default configuration
├── cookbook/                     # Jupyter notebook examples
│   ├── pageindex_RAG_simple.ipynb      # Simple vectorless RAG
│   ├── vision_RAG_pageindex.ipynb      # Vision-based RAG (no OCR)
│   ├── agentic_retrieval.ipynb         # Agentic retrieval
│   └── pageIndex_chat_quickstart.ipynb # Chat API quickstart
├── tutorials/                   # Guides
│   ├── doc-search/              # Multi-document search strategies
│   └── tree-search/             # Tree search + expert knowledge
├── tests/
│   ├── pdfs/                    # 8 sample PDFs
│   └── results/                 # Pre-generated JSON outputs
└── data/                        # Additional sample PDF
```

---

## Architecture Deep Dive

### PDF Processing Pipeline (`page_index.py`)

The pipeline uses a **fallback cascade** strategy:

**Step 1 — TOC Detection** (`check_toc`):
- Scans first N pages for a table of contents via per-page LLM prompts
- Determines if TOC includes page numbers

**Step 2 — Structure Extraction** (one of three modes):

| Mode | When | How |
|---|---|---|
| `process_toc_with_page_numbers` | TOC found with page numbers | Transform TOC → JSON, calculate page offset, map sections |
| `process_toc_no_page_numbers` | TOC found without page numbers | Transform TOC → JSON, scan doc to locate each section |
| `process_no_toc` | No TOC found | LLM generates structure from scratch in token-bounded groups |

**Step 3 — Verification** (`verify_toc`):
- For each section, concurrently asks LLM: "Does this title appear on this page?"
- Computes accuracy percentage

**Step 4 — Self-Correction**:
- If accuracy >= 60%: `fix_incorrect_toc_with_retries()` fixes wrong entries (up to 3 attempts)
- If accuracy < 60%: Falls back to next simpler mode

**Step 5 — Recursive Splitting** (`process_large_node_recursively`):
- Leaf nodes exceeding `max_page_num_each_node` AND `max_token_num_each_node` are subdivided

**Step 6 — Post-Processing**:
- Assign sequential node IDs (`write_node_id`)
- Generate summaries concurrently (`generate_summaries_for_structure`)
- Optionally generate doc description

### Markdown Processing Pipeline (`page_index_md.py`)

Simpler pipeline:
1. Parse `#` headings (respecting code blocks)
2. Assign text between headings to nodes
3. Optional: tree thinning (merge small nodes)
4. Build nested tree from flat heading list
5. Optional: generate summaries, node IDs

### Utilities (`utils.py`)

| Function | Purpose |
|---|---|
| `ChatGPT_API()` | Sync OpenAI API call with 10 retries |
| `ChatGPT_API_async()` | Async OpenAI API call with 10 retries |
| `count_tokens()` | Token counting via tiktoken |
| `extract_json()` | Robust JSON extraction from LLM output |
| `get_page_tokens()` | PDF text extraction (PyPDF2/PyMuPDF) |
| `list_to_tree()` | Convert flat list → nested tree |
| `ConfigLoader` | YAML config with merge/validation |
| `JsonLogger` | Log processing steps to JSON files |

---

## Dependencies

| Package | Purpose |
|---|---|
| `openai` (1.101.0) | LLM API calls for all reasoning steps |
| `pymupdf` (1.26.4) | PDF text extraction (alternative engine) |
| `PyPDF2` (3.0.1) | PDF text extraction (primary engine) |
| `python-dotenv` (1.1.0) | Load API key from `.env` |
| `tiktoken` (0.11.0) | Token counting for text splitting |
| `pyyaml` (6.0.2) | Configuration file parsing |

**External requirement**: OpenAI API key set as `CHATGPT_API_KEY` in `.env`.

---

## Cookbooks & Tutorials

### Cookbooks (Jupyter Notebooks)

1. **`pageindex_RAG_simple.ipynb`** — Minimal vectorless RAG: build tree → tree search → extract context → answer
2. **`vision_RAG_pageindex.ipynb`** — Vision-based RAG: uses page images instead of OCR text
3. **`agentic_retrieval.ipynb`** — Agentic retrieval using the commercial Chat API
4. **`pageIndex_chat_quickstart.ipynb`** — Chat API quickstart

### Tutorials

- **Doc Search** (`tutorials/doc-search/`): Strategies for multi-document search — by metadata, semantics, or description
- **Tree Search** (`tutorials/tree-search/`): How to traverse the tree with expert knowledge prompts

---

## Commercial Ecosystem

Beyond this open-source repo, PageIndex has a commercial offering:

- **Chat Platform**: [chat.pageindex.ai](https://chat.pageindex.ai) — ChatGPT-style interface for document QA
- **MCP Integration**: [pageindex.ai/mcp](https://pageindex.ai/mcp) — Use with Claude, Cursor, etc.
- **REST API**: [docs.pageindex.ai](https://docs.pageindex.ai) — Submit documents, retrieve trees, chat with docs
- **Enterprise**: Private/on-prem deployment available

---

## Common Patterns & Tips

1. **API key**: Use `CHATGPT_API_KEY` (not `OPENAI_API_KEY`) in your `.env` file
2. **Cost awareness**: Each PDF run makes many LLM calls (TOC detection, transformation, verification, correction, summaries). Large documents = more API costs.
3. **Model choice**: GPT-4o is default and recommended. Cheaper models may reduce quality.
4. **Large documents**: The recursive splitting handles long docs automatically, but expect more API calls.
5. **Custom retrieval**: The open-source code generates the tree; for retrieval, see the cookbooks or implement your own tree-search prompts.
6. **No formal tests**: Validate changes manually using sample PDFs in `tests/pdfs/` and comparing with `tests/results/`.
