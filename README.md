# LLM Fine-Tuning on JURECA with Unsloth and LoRA

A minimal, reproducible example for fine-tuning LLMs on JURECA
using Unsloth, LoRA, and Slurm.

**[Full Tutorial](https://kowanietz.com/notes/jureca-lora-tutorial)**

## Prerequisites

- Access to [JURECA](https://www.fz-juelich.de/en/jsc/systems/supercomputers/jureca) with a GPU allocation
- [uv](https://docs.astral.sh/uv/) - `module load uv`

## Setup

Adjust `ACCOUNT` and `ROOT` in `env.sh` to match your JURECA
project and scratch directory.

```bash
module load uv
source env.sh
uv sync --locked
```

## Prepare the model and dataset

Run these scripts on a login node to download both:

```bash
uv run python scripts/prepare_model.py
uv run python scripts/prepare_data.py
```

Model and dataset revision are pinned for reproducibility. 

## Training

Submit a single-GPU training job (one GPU is needed but you can only request a full node):

```bash
sbatch --account="$ACCOUNT" \
    --output="$LOG_DIR/lora-%j.log" \
    slurm/train.sh
```

Monitor the job using `squeue` or [LLview](https://llview.fz-juelich.de/).

Inspect the log via `tail -f $LOG_DIR/lora-<jobid>.log`. It should look roughly like [this](logs/train.log).

## Resuming training

Resume an interrupted run from an existing checkpoint:

```bash
sbatch --account="$ACCOUNT" \
    --output="$LOG_DIR/lora-%j.log" \
    slurm/train.sh \
    --resume-from-checkpoint \
    "$CHECKPOINT_DIR/jureca-lora-unsloth/<checkpoint>"
```

To train for an additional epoch, increase the total epoch budget:

```bash
sbatch --account="$ACCOUNT" \
    --output="$LOG_DIR/lora-%j.log" \
    slurm/train.sh \
    --epochs 2 \
    --resume-from-checkpoint \
    "$CHECKPOINT_DIR/jureca-lora-unsloth/checkpoint-256"
```

`--epochs` specifies the total number of epochs, not the number
of additional epochs. Adjust the checkpoint path to an available
checkpoint.

## Inference

Run an inference smoke test to verify that the trained adapter
can be loaded and used for generation:

```bash
sbatch --account="$ACCOUNT" \
    --output="$LOG_DIR/inference-%j.log" \
    slurm/inference.sh
```

The script generates responses to three predefined prompts using
the adapter saved in `final/`. Feel free to try different prompts in `scripts/inference.py`.

Reference logs for training, resuming, extending, and inference
are available in [logs/](logs/).

## Acknowledgement

We gratefully acknowledge the computing time granted by the John von Neumann Institute for Computing ([NIC](https://www.john-von-neumann-institut.de/)) and provided on the supercomputer JURECA at Jülich Supercomputing Centre ([JSC](https://www.fz-juelich.de/en/jsc)).

## Resources

- [JURECA Documentation](https://apps.fz-juelich.de/jsc/hps/jureca/)
- [Unsloth](https://github.com/unslothai/unsloth)
- [TRL](https://huggingface.co/docs/trl/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
