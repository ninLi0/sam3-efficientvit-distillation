# Source this file to use the project's Python environment and caches.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="$REPO/.cache"
export REPO
export XDG_CACHE_HOME="$CACHE" UV_CACHE_DIR="$CACHE/uv" UV_PYTHON_INSTALL_DIR="$CACHE/uv-python" UV_NO_CONFIG=1 \
       PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR="$CACHE/pip" HF_HOME="$CACHE/huggingface" TORCH_HOME="$CACHE/torch" \
       TRITON_HOME="$CACHE/triton-home" TRITON_CACHE_DIR="$CACHE/triton" CUDA_CACHE_PATH="$CACHE/nv" \
       MPLCONFIGDIR="$CACHE/matplotlib" NETRC="$CACHE/no-netrc" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
PY="$REPO/.venv/bin/python"
# Use node-local runtime caches so ONNX Runtime's SQLite database stays off the network filesystem.
if [ -n "${SLURM_JOB_ID:-}" ]; then
  JOBTMP=$(mktemp -d "${TMPDIR:-/tmp}/sam3d-$SLURM_JOB_ID-XXXX")
  trap 'rm -rf "$JOBTMP"' EXIT
  export XDG_CACHE_HOME="$JOBTMP" TRITON_HOME="$JOBTMP/triton-home" TRITON_CACHE_DIR="$JOBTMP/triton" \
         CUDA_CACHE_PATH="$JOBTMP/nv" MPLCONFIGDIR="$JOBTMP/matplotlib"
fi
