# Agricultural Multi-Input Multimodal Assistant

This repository now starts from the main model architecture instead of the app layer.

The current implementation provides:
- a trainable multimodal wrapper around a causal LLM,
- separate projectors for crop images, PDF figures, and audio features,
- modality-type embeddings,
- prefix-token fusion into the LLM input space,
- helpers to freeze backbones and train adapters first.
- real feature extraction scripts for images, PDF figures, and audio,
- a manifest builder for training JSONL creation,
- a PlantVillage preparation script to start real image-projector training quickly.

## Current focus

The architecture assumes:
- a pretrained causal LLM from Hugging Face,
- external feature extractors for vision and audio,
- team-trained projection and fusion modules.

## Default pretrained LLM

The current training path is designed around:
- `Qwen/Qwen2.5-0.5B-Instruct`

This is a practical default because it is small enough to start adapter training on modest hardware while still being instruction-tuned and easy to load through `transformers`.

## Main files

- `src/agri_mllm/modeling/config.py`
- `src/agri_mllm/modeling/types.py`
- `src/agri_mllm/modeling/projectors.py`
- `src/agri_mllm/modeling/architecture.py`
- `src/agri_mllm/training/data.py`
- `src/agri_mllm/training/train_adapters.py`
- `scripts/server_setup.sh`
- `scripts/server_train.sh`
- `scripts/server_prepare_and_train.sh`
- `scripts/generate_sample_features.py`
- `scripts/extract_image_features.py`
- `scripts/extract_pdf_figure_features.py`
- `scripts/extract_audio_features.py`
- `scripts/build_train_manifest.py`
- `scripts/prepare_plantvillage_training.py`
- `docs/server-training.md`

## Next step

Connect:
- a vision encoder that produces `crop_image_features` and `pdf_figure_features`,
- an ASR or audio encoder that produces `audio_features`,
- a training loop for agriculture QA and multimodal alignment.

## Local example training command

```powershell
py -3 -m agri_mllm.training.train_adapters `
  --train-jsonl data/processed/train.jsonl `
  --crop-image-dim 1024 `
  --pdf-figure-dim 1024 `
  --audio-dim 768 `
  --batch-size 2 `
  --epochs 1 `
  --output-dir outputs/adapter_training
```

If your environment cannot run `py -3`, use the Python launcher available on your machine instead.

## Server training

For Linux GPU servers, use:

```bash
chmod +x scripts/server_setup.sh scripts/server_train.sh
./scripts/server_setup.sh
source .venv/bin/activate
./scripts/server_train.sh
```

Full server instructions are in `docs/server-training.md`.

If virtualenv creation fails on Colab or a managed notebook environment, use:

```bash
USE_VENV=0 ./scripts/server_setup.sh
```

## One-command pipeline

You can also run preparation plus training with one script:

```bash
chmod +x scripts/server_prepare_and_train.sh
./scripts/server_prepare_and_train.sh
```

Default mode is `plantvillage`.

## Training data format

The adapter training loop expects a JSONL file with records like:

```json
{
  "prompt": "What disease symptoms match this tomato leaf image?",
  "answer": "The visible dark concentric spots are consistent with early blight.",
  "crop_image_feature_path": "data/processed/features/crop_image_0001.pt",
  "pdf_figure_feature_path": "data/processed/features/figure_0032.pt",
  "audio_feature_path": "data/processed/features/audio_0010.pt"
}
```

Each feature file should contain either:
- a tensor shaped `[feature_dim]`, or
- a tensor shaped `[sequence_length, feature_dim]`

The training loop pads variable-length modality sequences inside the batch and masks unused prefix tokens automatically.

## Included sample data

This repo now includes:
- `data/processed/train.jsonl`
- `data/processed/features/`

The JSONL is included directly.
The `.pt` feature tensors should be generated on the server after PyTorch is installed:

```bash
python scripts/generate_sample_features.py
```

That creates small dummy tensors matching the sample `train.jsonl`.

## Real training data pipeline

You can now prepare real features in three ways:

### 1. Fastest path: PlantVillage image-only training

```bash
MODE=plantvillage PV_CONFIG_NAME=color PV_MAX_SAMPLES=512 ./scripts/server_prepare_and_train.sh
```

This downloads PlantVillage, extracts real crop-image features, writes `data/plantvillage/train.jsonl`, and starts training automatically.

### 2. Real crop-image features from your own image folder

```bash
python scripts/extract_image_features.py \
  --input-dir data/raw/crop_images \
  --output-dir data/processed/crop_image_features
```

### 3. Real PDF-figure features from agricultural papers

```bash
python scripts/extract_pdf_figure_features.py \
  --pdf-dir data/raw/papers \
  --figure-image-dir data/interim/extracted_figures \
  --feature-dir data/processed/pdf_figure_features
```

### 4. Real audio features

```bash
python scripts/extract_audio_features.py \
  --input-dir data/raw/audio \
  --output-dir data/processed/audio_features
```

### 5. Build the final training manifest

Prepare an annotations JSONL with:
- `prompt`
- `answer`
- optional `crop_image_id`
- optional `pdf_figure_id`
- optional `audio_id`

Then run:

```bash
python scripts/build_train_manifest.py \
  --annotations-jsonl data/annotations/train_annotations.jsonl \
  --output-jsonl data/processed/train.jsonl \
  --crop-feature-dir data/processed/crop_image_features \
  --pdf-feature-dir data/processed/pdf_figure_features \
  --audio-feature-dir data/processed/audio_features
```

Or use one command in custom mode:

```bash
MODE=custom \
ANNOTATIONS_JSONL=data/annotations/train_annotations.jsonl \
CROP_IMAGE_INPUT_DIR=data/raw/crop_images \
PDF_INPUT_DIR=data/raw/papers \
AUDIO_INPUT_DIR=data/raw/audio \
TRAIN_JSONL=data/processed/train.jsonl \
./scripts/server_prepare_and_train.sh
```

## One-file Colab fine-tuning (agriculture text QA)

If you upload this project as a zip to Colab, you can run one Python file that:
- installs missing fine-tuning dependencies,
- downloads public agriculture QA datasets,
- builds a merged JSONL,
- trains LoRA adapters on top of `Qwen/Qwen2.5-0.5B-Instruct`.

Run from the project root in Colab:

```bash
python scripts/colab_finetune_agri.py
```

This default is tuned for a fast run (about 1 hour on a Colab T4 in most cases):
- one dataset (`KisanVaani/agriculture-qa-english-only`),
- capped samples (`--max-samples 8000`),
- capped training steps (`--max-steps 450`),
- no validation split by default (`--val-split 0`).

Recommended authenticated run (avoids slow HF unauthenticated throttling):

```bash
export HF_TOKEN="your_hf_token"
python scripts/colab_finetune_agri.py
```

To train on all three agriculture datasets (slower):

```bash
python scripts/colab_finetune_agri.py --include-extra-datasets --max-samples 0 --max-steps 0 --val-split 0.05
```

Optional lighter run for faster experiments:

```bash
python scripts/colab_finetune_agri.py --max-samples 4000 --max-steps 250
```

Artifacts are saved to:
- `outputs/qwen_agri_lora/`
- `data/processed/agri_train.jsonl`
