#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
TRAIN_JSONL="${TRAIN_JSONL:-data/processed/train.jsonl}"
VAL_JSONL="${VAL_JSONL:-}"
VAL_SPLIT_RATIO="${VAL_SPLIT_RATIO:-0.1}"
VAL_SPLIT_SEED="${VAL_SPLIT_SEED:-42}"
ROOT_DIR="${ROOT_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/adapter_training}"

CROP_IMAGE_DIM="${CROP_IMAGE_DIM:-0}"
PDF_FIGURE_DIM="${PDF_FIGURE_DIM:-0}"
AUDIO_DIM="${AUDIO_DIM:-0}"

PROJECTOR_HIDDEN_DIM="${PROJECTOR_HIDDEN_DIM:-1024}"
PROJECTOR_LAYERS="${PROJECTOR_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.1}"

BATCH_SIZE="${BATCH_SIZE:-2}"
EPOCHS="${EPOCHS:-1}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
MAX_LENGTH="${MAX_LENGTH:-512}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
UNFREEZE_LAST_N_LAYERS="${UNFREEZE_LAST_N_LAYERS:-0}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-0}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
FOCUS_MODALITY="${FOCUS_MODALITY:-all}"
TRAIN_CROP_IMAGE_ADAPTER="${TRAIN_CROP_IMAGE_ADAPTER:-1}"
TRAIN_PDF_FIGURE_ADAPTER="${TRAIN_PDF_FIGURE_ADAPTER:-1}"
TRAIN_AUDIO_ADAPTER="${TRAIN_AUDIO_ADAPTER:-1}"
FOCUS_MODALITY="${FOCUS_MODALITY:-all}"

EXTRA_ARGS=()
if [[ -n "${ROOT_DIR}" ]]; then
  EXTRA_ARGS+=(--root-dir "${ROOT_DIR}")
fi
if [[ -n "${VAL_JSONL}" ]]; then
  EXTRA_ARGS+=(--val-jsonl "${VAL_JSONL}")
fi

echo "[train] model=${MODEL_NAME}"
echo "[train] train_jsonl=${TRAIN_JSONL}"
if [[ -n "${VAL_JSONL}" ]]; then
  echo "[train] val_jsonl=${VAL_JSONL}"
else
  echo "[train] val_split_ratio=${VAL_SPLIT_RATIO}"
fi
echo "[train] output_dir=${OUTPUT_DIR}"
echo "[train] device=${DEVICE}"
echo "[train] focus_modality=${FOCUS_MODALITY}"
echo "[train] train_crop_image_adapter=${TRAIN_CROP_IMAGE_ADAPTER}"
echo "[train] train_pdf_figure_adapter=${TRAIN_PDF_FIGURE_ADAPTER}"
echo "[train] train_audio_adapter=${TRAIN_AUDIO_ADAPTER}"

python -m agri_mllm.training.train_adapters \
  --model-name "${MODEL_NAME}" \
  --train-jsonl "${TRAIN_JSONL}" \
  --val-split-ratio "${VAL_SPLIT_RATIO}" \
  --val-split-seed "${VAL_SPLIT_SEED}" \
  --output-dir "${OUTPUT_DIR}" \
  --crop-image-dim "${CROP_IMAGE_DIM}" \
  --pdf-figure-dim "${PDF_FIGURE_DIM}" \
  --audio-dim "${AUDIO_DIM}" \
  --projector-hidden-dim "${PROJECTOR_HIDDEN_DIM}" \
  --projector-layers "${PROJECTOR_LAYERS}" \
  --dropout "${DROPOUT}" \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --learning-rate "${LEARNING_RATE}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --max-length "${MAX_LENGTH}" \
  --grad-accum-steps "${GRAD_ACCUM_STEPS}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --unfreeze-last-n-layers "${UNFREEZE_LAST_N_LAYERS}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --torch-dtype "${TORCH_DTYPE}" \
  --focus-modality "${FOCUS_MODALITY}" \
  --train-crop-image-adapter "${TRAIN_CROP_IMAGE_ADAPTER}" \
  --train-pdf-figure-adapter "${TRAIN_PDF_FIGURE_ADAPTER}" \
  --train-audio-adapter "${TRAIN_AUDIO_ADAPTER}" \
  "${EXTRA_ARGS[@]}"
