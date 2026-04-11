#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
MODE="${MODE:-plantvillage}"

DEVICE="${DEVICE:-cuda}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"

BATCH_SIZE="${BATCH_SIZE:-2}"
EPOCHS="${EPOCHS:-1}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
MAX_LENGTH="${MAX_LENGTH:-512}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
PROJECTOR_HIDDEN_DIM="${PROJECTOR_HIDDEN_DIM:-1024}"
PROJECTOR_LAYERS="${PROJECTOR_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.1}"
UNFREEZE_LAST_N_LAYERS="${UNFREEZE_LAST_N_LAYERS:-0}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-0}"
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/adapter_training}"

TRAIN_JSONL="${TRAIN_JSONL:-}"
ROOT_DIR="${ROOT_DIR:-}"

run_training() {
  local train_jsonl="$1"

  echo "[pipeline] starting training"
  echo "[pipeline] train_jsonl=${train_jsonl}"

  TRAIN_JSONL="${train_jsonl}" \
  ROOT_DIR="${ROOT_DIR}" \
  MODEL_NAME="${MODEL_NAME}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  DEVICE="${DEVICE}" \
  TORCH_DTYPE="${TORCH_DTYPE}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  EPOCHS="${EPOCHS}" \
  LEARNING_RATE="${LEARNING_RATE}" \
  WEIGHT_DECAY="${WEIGHT_DECAY}" \
  MAX_LENGTH="${MAX_LENGTH}" \
  GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS}" \
  PROJECTOR_HIDDEN_DIM="${PROJECTOR_HIDDEN_DIM}" \
  PROJECTOR_LAYERS="${PROJECTOR_LAYERS}" \
  DROPOUT="${DROPOUT}" \
  UNFREEZE_LAST_N_LAYERS="${UNFREEZE_LAST_N_LAYERS}" \
  SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS}" \
  SEED="${SEED}" \
  ./scripts/server_train.sh
}

prepare_sample() {
  local sample_output_dir="${SAMPLE_OUTPUT_DIR:-data/processed/features}"
  local sample_count="${SAMPLE_COUNT:-3}"
  local crop_image_dim="${CROP_IMAGE_DIM:-1024}"
  local pdf_figure_dim="${PDF_FIGURE_DIM:-1024}"
  local audio_dim="${AUDIO_DIM:-768}"
  local sample_train_jsonl="${TRAIN_JSONL:-data/processed/train.jsonl}"

  echo "[pipeline] generating dummy sample features"
  "${PYTHON_BIN}" scripts/generate_sample_features.py \
    --output-dir "${sample_output_dir}" \
    --count "${sample_count}" \
    --crop-image-dim "${crop_image_dim}" \
    --pdf-figure-dim "${pdf_figure_dim}" \
    --audio-dim "${audio_dim}" \
    --seed "${SEED}"

  run_training "${sample_train_jsonl}"
}

prepare_plantvillage() {
  local pv_output_root="${PV_OUTPUT_ROOT:-data/plantvillage}"
  local pv_config_name="${PV_CONFIG_NAME:-default}"
  local pv_split="${PV_SPLIT:-train}"
  local pv_max_samples="${PV_MAX_SAMPLES:-512}"
  local pv_feature_model_name="${PV_FEATURE_MODEL_NAME:-openai/clip-vit-base-patch32}"
  local pv_feature_batch_size="${PV_FEATURE_BATCH_SIZE:-8}"
  local pv_train_jsonl="${TRAIN_JSONL:-${pv_output_root}/train.jsonl}"

  echo "[pipeline] preparing PlantVillage features"
  "${PYTHON_BIN}" scripts/prepare_plantvillage_training.py \
    --output-root "${pv_output_root}" \
    --config-name "${pv_config_name}" \
    --split "${pv_split}" \
    --max-samples "${pv_max_samples}" \
    --model-name "${pv_feature_model_name}" \
    --batch-size "${pv_feature_batch_size}" \
    --device "${DEVICE}"

  run_training "${pv_train_jsonl}"
}

prepare_custom() {
  local annotations_jsonl="${ANNOTATIONS_JSONL:-}"
  local final_train_jsonl="${TRAIN_JSONL:-data/processed/train.jsonl}"

  if [[ -z "${annotations_jsonl}" ]]; then
    echo "[pipeline] MODE=custom requires ANNOTATIONS_JSONL"
    exit 1
  fi

  local crop_image_input_dir="${CROP_IMAGE_INPUT_DIR:-}"
  local crop_feature_dir="${CROP_FEATURE_DIR:-data/processed/crop_image_features}"
  local crop_feature_model_name="${CROP_FEATURE_MODEL_NAME:-openai/clip-vit-base-patch32}"
  local crop_feature_batch_size="${CROP_FEATURE_BATCH_SIZE:-8}"

  local pdf_dir="${PDF_INPUT_DIR:-}"
  local figure_image_dir="${PDF_FIGURE_IMAGE_DIR:-data/interim/extracted_figures}"
  local pdf_feature_dir="${PDF_FEATURE_DIR:-data/processed/pdf_figure_features}"
  local pdf_feature_model_name="${PDF_FEATURE_MODEL_NAME:-openai/clip-vit-base-patch32}"

  local audio_input_dir="${AUDIO_INPUT_DIR:-}"
  local audio_feature_dir="${AUDIO_FEATURE_DIR:-data/processed/audio_features}"
  local audio_feature_model_name="${AUDIO_FEATURE_MODEL_NAME:-facebook/wav2vec2-base-960h}"
  local audio_pooling="${AUDIO_POOLING:-mean}"

  if [[ -n "${crop_image_input_dir}" ]]; then
    echo "[pipeline] extracting crop image features"
    "${PYTHON_BIN}" scripts/extract_image_features.py \
      --input-dir "${crop_image_input_dir}" \
      --output-dir "${crop_feature_dir}" \
      --model-name "${crop_feature_model_name}" \
      --batch-size "${crop_feature_batch_size}" \
      --device "${DEVICE}"
  fi

  if [[ -n "${pdf_dir}" ]]; then
    echo "[pipeline] extracting PDF figure features"
    "${PYTHON_BIN}" scripts/extract_pdf_figure_features.py \
      --pdf-dir "${pdf_dir}" \
      --figure-image-dir "${figure_image_dir}" \
      --feature-dir "${pdf_feature_dir}" \
      --model-name "${pdf_feature_model_name}" \
      --device "${DEVICE}"
  fi

  if [[ -n "${audio_input_dir}" ]]; then
    echo "[pipeline] extracting audio features"
    "${PYTHON_BIN}" scripts/extract_audio_features.py \
      --input-dir "${audio_input_dir}" \
      --output-dir "${audio_feature_dir}" \
      --model-name "${audio_feature_model_name}" \
      --pooling "${audio_pooling}" \
      --device "${DEVICE}"
  fi

  echo "[pipeline] building training manifest"
  "${PYTHON_BIN}" scripts/build_train_manifest.py \
    --annotations-jsonl "${annotations_jsonl}" \
    --output-jsonl "${final_train_jsonl}" \
    --crop-feature-dir "${crop_feature_dir}" \
    --pdf-feature-dir "${pdf_feature_dir}" \
    --audio-feature-dir "${audio_feature_dir}"

  run_training "${final_train_jsonl}"
}

echo "[pipeline] mode=${MODE}"
echo "[pipeline] python=${PYTHON_BIN}"
echo "[pipeline] device=${DEVICE}"

case "${MODE}" in
  sample)
    prepare_sample
    ;;
  plantvillage)
    prepare_plantvillage
    ;;
  custom)
    prepare_custom
    ;;
  *)
    echo "[pipeline] unsupported MODE=${MODE}"
    echo "[pipeline] supported modes: sample, plantvillage, custom"
    exit 1
    ;;
esac
