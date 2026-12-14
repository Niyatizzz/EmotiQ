#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_github.sh
# Sets up the local Git repository and prepares it for GitHub.
#
# Run this script ONCE after cloning / setting up the project locally.
# It does NOT push to GitHub — you must do that manually after reviewing.
#
# Usage:
#   chmod +x setup_github.sh
#   ./setup_github.sh
# ─────────────────────────────────────────────────────────────────────────────

set -e

REPO_NAME="distilbert-llm-emotion-intelligence"

echo "=== Initialising Git repository: $REPO_NAME ==="
echo ""

# Initialise git if not already done
if [ ! -d ".git" ]; then
    git init
    echo "Git initialised."
else
    echo "Git already initialised."
fi

# Set default branch name
git checkout -b main 2>/dev/null || git checkout main

# Stage all files
git add \
    emotion_classification_finetuning.ipynb \
    emotion_llm_pipeline.ipynb \
    inference.py \
    requirements.txt \
    .gitignore \
    .env.example \
    README.md \
    src/__init__.py \
    src/encoder.py \
    src/decoder.py \
    src/pipeline.py \
    src/prompt_builder.py

echo ""
echo "=== Staged files ==="
git status

echo ""
echo "=== Making initial commit ==="
git commit -m "Initial commit: DistilBERT encoder + Qwen2.5 decoder emotion pipeline

- Fine-tuned DistilBERT (distilbert-base-uncased) on dair-ai/emotion
  - 6-class emotion classification: sadness, joy, love, anger, fear, surprise
  - Test accuracy: 92.30%, Macro F1: 0.8720
  - Beats TF-IDF + Logistic Regression baseline (88.65%)

- Qwen2.5-1.5B-Instruct decoder integration
  - Pretrained only (not fine-tuned)
  - Generates contextual interpretation, explanation, empathetic response
  - Structured JSON output with fallback handling
  - 4-bit quantization for T4 GPU compatibility

- Modular architecture: encoder, decoder, and pipeline are independent
- CLI inference script (inference.py)
- Two Jupyter notebooks (fine-tuning + pipeline)
"

echo ""
echo "=== Done ==="
echo ""
echo "Next steps:"
echo "  1. Create a new repository on GitHub:"
echo "     https://github.com/new"
echo "     Name: $REPO_NAME"
echo "     Visibility: Public (or Private)"
echo "     Do NOT initialise with README, .gitignore, or license."
echo ""
echo "  2. Add the remote and push:"
echo "     git remote add origin https://github.com/YOUR_USERNAME/$REPO_NAME.git"
echo "     git push -u origin main"
echo ""
echo "  Review all files before pushing."
