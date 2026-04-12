# Server Training Guide

This project is designed to be developed locally and trained on a Linux GPU server.

## Recommended server workflow

1. Upload the repository to the server.
2. Upload your training JSONL and precomputed `.pt` feature files.
3. Create the virtual environment.
4. Install the package in editable mode.
5. Run the training launcher.
6. Download the saved adapter weights from `outputs/adapter_training/`.

If you want one command for both preparation and training, use:
- `scripts/server_prepare_and_train.sh`

## Files to upload

At minimum, upload:
- the full repository,
- `data/processed/train.jsonl`,
- the feature tensors referenced in that JSONL.

If you only want to test the pipeline first, you can generate dummy `.pt` tensors on the server:

```bash
python scripts/generate_sample_features.py
```

If you want to start with real data immediately, the fastest real path is:

```bash
python scripts/prepare_plantvillage_training.py --max-samples 512
```

That writes a real image-only training set you can use for adapter training right away.

## 1. Connect to the server

Example:

```bash
ssh your_user@your_server
```

## 2. Clone or copy the repo

Example with git:

```bash
git clone <your-repo-url>
cd Multimodal-LLMs-Project
```

Or copy the project directory with `scp` or `rsync`.

## 3. Set up the environment

```bash
chmod +x scripts/server_setup.sh
./scripts/server_setup.sh
source .venv/bin/activate
```

This uses `python3` by default. If your server uses another binary:

```bash
PYTHON_BIN=python3.10 ./scripts/server_setup.sh
```

If virtualenv creation fails, especially on Colab or notebook-style environments, install directly into the current Python environment:

```bash
USE_VENV=0 ./scripts/server_setup.sh
```

## 4. Launch training

```bash
chmod +x scripts/server_train.sh
./scripts/server_train.sh
```

## 4b. Run preparation plus training in one command

### PlantVillage mode

```bash
chmod +x scripts/server_prepare_and_train.sh
MODE=plantvillage PV_CONFIG_NAME=color PV_MAX_SAMPLES=512 ./scripts/server_prepare_and_train.sh
```

### Sample smoke-test mode

```bash
MODE=sample ./scripts/server_prepare_and_train.sh
```

### Custom multimodal mode

```bash
MODE=custom \
ANNOTATIONS_JSONL=data/annotations/train_annotations.jsonl \
CROP_IMAGE_INPUT_DIR=data/raw/crop_images \
PDF_INPUT_DIR=data/raw/papers \
AUDIO_INPUT_DIR=data/raw/audio \
TRAIN_JSONL=data/processed/train.jsonl \
./scripts/server_prepare_and_train.sh
```

### Web multimodal mode

This mode downloads the non-image data from the web:
- `google/fleurs` for audio prompts/transcripts,
- arXiv PDFs for figure extraction.

```bash
MODE=web \
PV_CONFIG_NAME=color \
PV_MAX_SAMPLES=512 \
AUDIO_DATASET_NAME=google/fleurs \
AUDIO_DATASET_CONFIG=en_us \
AUDIO_MAX_SAMPLES=128 \
PDF_QUERIES="plant disease crop agriculture leaf" \
PDF_MAX_PDFS=24 \
BATCH_SIZE=2 \
EPOCHS=1 \
DEVICE=cuda \
./scripts/server_prepare_and_train.sh
```

For the PlantVillage-prepared dataset, a direct command is:

```bash
python -m agri_mllm.training.train_adapters \
  --train-jsonl data/plantvillage/train.jsonl \
  --batch-size 2 \
  --epochs 1 \
  --output-dir outputs/plantvillage_adapter_training
```

## 5. Override settings with environment variables

Example:

```bash
MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct \
TRAIN_JSONL=data/processed/train.jsonl \
CROP_IMAGE_DIM=1024 \
PDF_FIGURE_DIM=1024 \
AUDIO_DIM=768 \
BATCH_SIZE=2 \
EPOCHS=3 \
DEVICE=cuda \
TORCH_DTYPE=bfloat16 \
./scripts/server_train.sh
```

Validation defaults:
- If `VAL_JSONL` is not provided, training auto-creates a split from `TRAIN_JSONL`.
- Default split is `VAL_SPLIT_RATIO=0.1` with `VAL_SPLIT_SEED=42`.
- End-of-epoch logs include `[val] ... loss=... perplexity=...`.

Use explicit validation file:

```bash
TRAIN_JSONL=data/processed/train.jsonl \
VAL_JSONL=data/processed/val.jsonl \
./scripts/server_train.sh
```

Or override auto split ratio:

```bash
TRAIN_JSONL=data/processed/train.jsonl \
VAL_SPLIT_RATIO=0.2 \
VAL_SPLIT_SEED=123 \
./scripts/server_train.sh
```

## 6. Output files

After training, check:
- `outputs/adapter_training/adapter_state.pt`
- `outputs/adapter_training/training_args.json`
- `outputs/adapter_training/tokenizer/`

If checkpoint saving is enabled, you will also get:
- `outputs/adapter_training/checkpoint-step-*/`

## Important note on data dimensions

These must match your precomputed feature tensors:
- `CROP_IMAGE_DIM`
- `PDF_FIGURE_DIM`
- `AUDIO_DIM`

Examples:
- CLIP-like pooled image features are often `512` or `768`
- larger vision encoders may output `1024`
- audio features depend on your audio encoder

## Recommended first run

Use a small debug run first:

```bash
python scripts/generate_sample_features.py
BATCH_SIZE=1 \
EPOCHS=1 \
SAVE_EVERY_STEPS=10 \
./scripts/server_train.sh
```

## Hugging Face model access

If the server requires authentication for model downloads:

```bash
huggingface-cli login
```

Or set:

```bash
export HF_TOKEN=your_token_here
```

## What to do after training

Download these back to your local machine:
- adapter weights,
- tokenizer,
- training arguments.

Those are enough to continue inference and integration work locally.
