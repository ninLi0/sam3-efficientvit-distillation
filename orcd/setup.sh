#!/usr/bin/env bash
# Run bash orcd/setup.sh from the project directory on an ORCD login node.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"
mkdir -p runs/slurm
# Use the module's Python to install the uv version required for the pinned Python release.
if [ ! -x "$CACHE/uv-tool/bin/uv" ]; then
  MF_PY=$(bash -lc 'module load miniforge/26.7.2-0 >/dev/null 2>&1 && command -v python')
  "$MF_PY" -m venv "$CACHE/uv-tool"
  "$CACHE/uv-tool/bin/pip" install --quiet uv==0.13.10
fi
UV="$CACHE/uv-tool/bin/uv"
"$UV" --version
[ -x .venv/bin/python ] || "$UV" venv --managed-python --python 3.13.18 .venv
"$UV" pip install --python .venv/bin/python torch==2.15.0 torchvision==0.29.2
"$UV" pip install --python .venv/bin/python -r setup/requirements.txt
"$PY" setup/setup_vendor.py
"$PY" setup/download_checkpoints.py --only l0,l1,l2,xl1
"$PY" setup/download_data.py --only cod10k,cod10k-test,nc4k,coco
echo "== checks"
"$PY" setup/setup_vendor.py --check
"$PY" setup/download_checkpoints.py --verify-only --only l0,l1,l2,xl1
"$PY" setup/download_data.py --verify-only --only cod10k,cod10k-test,nc4k,coco
# Require the COD10K split check. The pilot downloads DIS5K separately.
split=$("$PY" analysis/pilot/make_split.py --check 2>&1 || true); echo "$split"
grep -q "^splits/cod10k-train-split.json: matches$" <<<"$split"
"$PY" -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'torchvision', torchvision.__version__)"
