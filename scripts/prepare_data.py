import os
from pathlib import Path

from datasets import load_dataset

DATASET = "databricks/databricks-dolly-15k"
REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
TRAIN_SIZE = 1024
VAL_SIZE = 128
SEED = 42

output_dir = Path(os.environ["DATASET_DIR"]) / "dolly-15k"


def format_example(example):
    prompt = example["instruction"].strip()
    context = example["context"].strip()

    if context:
        prompt += f"\n\n{context}"

    return {
        "prompt": [
            {"role": "user", "content": prompt},
        ],
        "completion": [
            {"role": "assistant", "content": example["response"].strip()},
        ],
    }


def main():
    dataset = load_dataset(
        DATASET,
        revision=REVISION,
        split="train",
    )

    dataset = dataset.shuffle(seed=SEED)
    dataset = dataset.select(range(TRAIN_SIZE + VAL_SIZE))

    dataset = dataset.map(
        format_example,
        remove_columns=dataset.column_names,
    )

    train = dataset.select(range(TRAIN_SIZE))
    val = dataset.select(range(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE))

    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_json(output_dir / "train.jsonl")
    val.to_json(output_dir / "val.jsonl")

    print(f"Training examples: {len(train)}")
    print(f"Validation examples: {len(val)}")
    print(f"Dataset saved to {output_dir}")


if __name__ == "__main__":
    main()
