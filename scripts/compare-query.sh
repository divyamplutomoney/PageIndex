#!/bin/bash
# Compare vectorless RAG (PageIndex) vs traditional vector RAG on the same query.
#
# Usage:
#   ./scripts/compare-query.sh "What are the penalties?"
#   PDF_PATH=./other.pdf TREE_PATH=./other_structure.json ./scripts/compare-query.sh "my question"

set -euo pipefail

source "$(dirname "$0")/config.sh"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <query>"
    echo ""
    echo "Runs both vectorless RAG (PageIndex) and traditional vector RAG"
    echo "on the same PDF and displays a side-by-side comparison."
    echo ""
    echo "Environment variables (all optional):"
    echo "  PDF_PATH   Path to the source PDF (default: data/86706.pdf)"
    echo "  TREE_PATH  Path to the tree structure JSON (default: results/86706_structure.json)"
    echo "  MODEL      OpenAI model to use (default: gpt-4o)"
    exit 1
fi

QUERY="$1"

# Validate inputs
if [ ! -f "$PDF_PATH" ]; then
    echo "Error: PDF not found: $PDF_PATH"
    exit 1
fi

if [ ! -f "$TREE_PATH" ]; then
    echo "Error: Tree structure not found: $TREE_PATH"
    echo "Generate one first: ./run.sh $PDF_PATH results/output.json"
    exit 1
fi

# Activate virtual environment
if [ -d "$VENV_PATH" ]; then
    source "$VENV_PATH/bin/activate"
fi

# Run comparison
python3 "$SCRIPT_DIR/compare.py" \
    --tree "$TREE_PATH" \
    --pdf "$PDF_PATH" \
    --model "$MODEL" \
    --query "$QUERY"
