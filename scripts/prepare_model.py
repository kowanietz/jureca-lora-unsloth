import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

if __name__ == "__main__":
    output_dir = Path(os.environ["MODEL_DIR"]) / "Qwen3-1.7B"

    snapshot_download(
        repo_id=MODEL,
        revision=REVISION,
        local_dir=output_dir,
    )

    print(f"Model saved to {output_dir}")
