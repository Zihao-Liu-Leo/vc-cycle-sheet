#!/usr/bin/env bash
# One-command flip from Private -> Public right before submitting the Vesuvius Monthly Progress Prize form.
set -euo pipefail

echo "[1/3] Flipping GitHub repository Zihao-Liu-Leo/vc-cycle-sheet to PUBLIC..."
gh repo edit Zihao-Liu-Leo/vc-cycle-sheet --visibility public --accept-visibility-change-consequences

echo "[2/3] Enabling GitHub Pages (GitHub Actions workflow) on Zihao-Liu-Leo/vc-cycle-sheet..."
gh api -X POST repos/Zihao-Liu-Leo/vc-cycle-sheet/pages -f build_type=workflow 2>/dev/null || \
  gh api -X PUT repos/Zihao-Liu-Leo/vc-cycle-sheet/pages -f build_type=workflow
gh workflow run pages.yml -R Zihao-Liu-Leo/vc-cycle-sheet || true

echo "[3/3] Flipping Hugging Face Space Leo2003818/vc-cycle-sheet to PUBLIC..."
python3 - << 'PY'
from huggingface_hub import HfApi
api = HfApi()
api.update_repo_visibility(repo_id="Leo2003818/vc-cycle-sheet", repo_type="space", private=False)
print("HF Space is now PUBLIC: https://huggingface.co/spaces/Leo2003818/vc-cycle-sheet")
PY

echo "ALL LIVE AND PUBLIC:"
echo "  GitHub Repo  : https://github.com/Zihao-Liu-Leo/vc-cycle-sheet"
echo "  GitHub Pages : https://zihao-liu-leo.github.io/vc-cycle-sheet/"
echo "  HF Workbench : https://huggingface.co/spaces/Leo2003818/vc-cycle-sheet"
