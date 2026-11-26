import argparse
import os
from pathlib import Path

from unsloth import FastLanguageModel

import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

MODEL_DIR = Path(os.environ["MODEL_DIR"]) / "Qwen3-1.7B"
DATASET_DIR = Path(os.environ["DATASET_DIR"]) / "dolly-15k"
OUTPUT_DIR = Path(os.environ["CHECKPOINT_DIR"]) / "jureca-lora-unsloth"

MAX_SEQ_LENGTH = 4096
SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    # load the model in BF16
    # https://unsloth.ai/docs/get-started/fine-tuning-llms-guide
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(MODEL_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        local_files_only=True,
    )

    # set up LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(DATASET_DIR / "train.jsonl"),
            "validation": str(DATASET_DIR / "val.jsonl"),
        },
    )

    # SFT with TRL
    # https://huggingface.co/docs/trl/en/sft_trainer
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=SFTConfig(
            output_dir=str(OUTPUT_DIR),
            max_length=MAX_SEQ_LENGTH,
            num_train_epochs=args.epochs,
            packing=False, # disable packing to keep the number of optimizer steps predictable
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,
            # optimizer steps = (examples * epochs) / (batch size * gradient accumulation steps * #GPUs)
            # (1024 * 1) / (1 * 4 * 1) = 256 optimizer steps
            learning_rate=2e-5,
            lr_scheduler_type="constant_with_warmup",
            warmup_steps=10,
            optim="adamw_torch",
            bf16=True,
            completion_only_loss=True,
            eos_token="<|im_end|>",
            logging_steps=10,
            eval_on_start=True,
            eval_strategy="epoch",
            save_strategy="steps",
            save_steps=50, # saves a checkpoint every 50 steps
            save_total_limit=2, # only retains two checkpoints at a time, discards old ones
            save_only_model=False, # retain optimizer and scheduler state for resuming
            report_to="none",
            seed=SEED,
        ),
    )

    trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint
    )

    trainer.save_model(str(OUTPUT_DIR / "final"))

    print(f"Peak allocated VRAM: "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"Peak reserved VRAM: "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
