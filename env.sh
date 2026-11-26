# JURECA-specific. Adjust this
export ACCOUNT="<project>"
export ROOT="/p/scratch/${ACCOUNT}/${USER}"

# Storage
export MODEL_DIR="$ROOT/models"
export DATASET_DIR="$ROOT/datasets"
export CHECKPOINT_DIR="$ROOT/checkpoints"
export LOG_DIR="$ROOT/logs"

# Caches (to avoid filling up $HOME)
export HF_HOME="$ROOT/cache/huggingface"
export UV_CACHE_DIR="$ROOT/cache/uv"
export TRITON_CACHE_DIR="$ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/torchinductor"

# Runtime
export PYTHONUNBUFFERED=1

# Create required directories
mkdir -p \
    "$MODEL_DIR" \
    "$DATASET_DIR" \
    "$CHECKPOINT_DIR" \
    "$LOG_DIR" \
    "$HF_HOME" \
    "$UV_CACHE_DIR" \
    "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR"
