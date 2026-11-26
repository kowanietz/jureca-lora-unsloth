import os
from pathlib import Path

from unsloth import FastLanguageModel

import torch

ADAPTER_DIR = Path(os.environ["CHECKPOINT_DIR"]) / "jureca-lora-unsloth" / "final"

PROMPTS = [
    "Explain the difference between RAM and VRAM.",
    "Write a Python function that checks whether a number is prime.",
    "Prove that P = NP. Make no mistakes.",
]


def main():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ADAPTER_DIR),
        max_seq_length=4096,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        local_files_only=True,
    )

    FastLanguageModel.for_inference(model)
    model.eval()

    for prompt in PROMPTS:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512, # if 512 is not enough to solve P = NP, try 1024
                do_sample=False,
            )

        response = tokenizer.decode(
            outputs[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        print(f"\nPrompt: {prompt}")
        print(f"Response: {response}")


if __name__ == "__main__":
    main()