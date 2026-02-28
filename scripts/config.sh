#!/bin/bash
# Shared configuration for PageIndex query scripts.
# Source this file from other scripts: source "$(dirname "$0")/config.sh"
# All values are overridable via environment variables.

# Resolve project root from this script's location
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Defaults (override via env vars)
PDF_PATH="${PDF_PATH:-$PROJECT_ROOT/data/86706.pdf}"
TREE_PATH="${TREE_PATH:-$PROJECT_ROOT/results/86706_structure.json}"
MODEL="${MODEL:-gpt-4o}"
VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/.venv}"
