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
TRAIN_CROP_IMAGE_ADAPTER="${TRAIN_CROP_IMAGE_ADAPTER:-1}"
TRAIN_PDF_FIGURE_ADAPTER="${TRAIN_PDF_FIGURE_ADAPTER:-1}"
TRAIN_AUDIO_ADAPTER="${TRAIN_AUDIO_ADAPTER:-1}"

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
  FOCUS_MODALITY="${FOCUS_MODALITY:-all}" \
  TRAIN_CROP_IMAGE_ADAPTER="${TRAIN_CROP_IMAGE_ADAPTER}" \
  TRAIN_PDF_FIGURE_ADAPTER="${TRAIN_PDF_FIGURE_ADAPTER}" \
  TRAIN_AUDIO_ADAPTER="${TRAIN_AUDIO_ADAPTER}" \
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

prepare_web() {
  local web_root="${WEB_ROOT:-data/web}"
  local crop_output_root="${CROP_OUTPUT_ROOT:-data/plantvillage}"
  local pv_config_name="${PV_CONFIG_NAME:-default}"
  local pv_split="${PV_SPLIT:-train}"
  local pv_max_samples="${PV_MAX_SAMPLES:-512}"
  local pv_feature_model_name="${PV_FEATURE_MODEL_NAME:-openai/clip-vit-base-patch32}"
  local pv_feature_batch_size="${PV_FEATURE_BATCH_SIZE:-8}"

  local audio_raw_dir="${AUDIO_RAW_DIR:-${web_root}/audio_raw}"
  local audio_as_text="${AUDIO_AS_TEXT:-0}"
  local audio_feature_dir="${AUDIO_FEATURE_DIR:-data/processed/audio_features}"
  local audio_dataset_name="${AUDIO_DATASET_NAME:-google/fleurs}"
  local audio_dataset_config="${AUDIO_DATASET_CONFIG:-en_us}"
  local audio_split="${AUDIO_SPLIT:-train}"
  local audio_max_samples="${AUDIO_MAX_SAMPLES:-128}"
  local audio_stt_annotations_jsonl="${AUDIO_STT_ANNOTATIONS_JSONL:-${web_root}/audio_stt_annotations.jsonl}"
  local audio_stt_model="${AUDIO_STT_MODEL:-whisper-large-v3-turbo}"
  local audio_stt_language="${AUDIO_STT_LANGUAGE:-}"
  local audio_stt_prompt="${AUDIO_STT_PROMPT:-Transcribe the spoken agricultural audio.}"
  local include_audio_text_in_train="${INCLUDE_AUDIO_TEXT_IN_TRAIN:-0}"

  local pdf_raw_dir="${PDF_RAW_DIR:-${web_root}/papers_raw}"
  local figure_image_dir="${PDF_FIGURE_IMAGE_DIR:-data/interim/extracted_figures}"
  local pdf_feature_dir="${PDF_FEATURE_DIR:-data/processed/pdf_figure_features}"
  local pdf_metadata_jsonl="${PDF_METADATA_JSONL:-${web_root}/paper_metadata.jsonl}"
  local pdf_annotations_jsonl="${PDF_ANNOTATIONS_JSONL:-${web_root}/pdf_annotations.jsonl}"
  local pdf_queries="${PDF_QUERIES:-plant disease crop agriculture leaf}"
  local pdf_max_pdfs="${PDF_MAX_PDFS:-24}"

  local audio_annotations_jsonl="${AUDIO_ANNOTATIONS_JSONL:-${web_root}/audio_annotations.jsonl}"
  local audio_annotations_for_merge="${audio_annotations_jsonl}"
  local crop_annotations_jsonl="${crop_output_root}/train.jsonl"
  local merged_annotations_jsonl="${web_root}/merged_annotations.jsonl"
  local final_train_jsonl="${TRAIN_JSONL:-data/processed/train.jsonl}"

  echo "[pipeline] preparing PlantVillage crop-image data"
  "${PYTHON_BIN}" scripts/prepare_plantvillage_training.py \
    --output-root "${crop_output_root}" \
    --config-name "${pv_config_name}" \
    --split "${pv_split}" \
    --max-samples "${pv_max_samples}" \
    --model-name "${pv_feature_model_name}" \
    --batch-size "${pv_feature_batch_size}" \
    --device "${DEVICE}" \
    --skip-training

  echo "[pipeline] downloading audio dataset"
  "${PYTHON_BIN}" scripts/download_audio_dataset.py \
    --dataset-name "${audio_dataset_name}" \
    --dataset-config "${audio_dataset_config}" \
    --split "${audio_split}" \
    --max-samples "${audio_max_samples}" \
    --output-dir "${audio_raw_dir}" \
    --annotations-jsonl "${audio_annotations_jsonl}"

  if [[ "${audio_as_text}" == "1" ]]; then
    echo "[pipeline] transcribing audio with Groq Whisper (text-only audio mode)"
    "${PYTHON_BIN}" scripts/transcribe_audio_groq.py \
      --input-dir "${audio_raw_dir}" \
      --output-jsonl "${audio_stt_annotations_jsonl}" \
      --model "${audio_stt_model}" \
      --language "${audio_stt_language}" \
      --prompt "${audio_stt_prompt}"

    audio_annotations_for_merge="${audio_stt_annotations_jsonl}"
    TRAIN_AUDIO_ADAPTER=0
  else
    echo "[pipeline] extracting audio features"
    "${PYTHON_BIN}" scripts/extract_audio_features.py \
      --input-dir "${audio_raw_dir}" \
      --output-dir "${audio_feature_dir}" \
      --model-name "${AUDIO_FEATURE_MODEL_NAME:-facebook/wav2vec2-base-960h}" \
      --pooling "${AUDIO_POOLING:-mean}" \
      --device "${DEVICE}"
  fi

  echo "[pipeline] downloading PDF dataset"
  "${PYTHON_BIN}" scripts/download_arxiv_pdfs.py \
    --queries "${pdf_queries}" \
    --max-pdfs "${pdf_max_pdfs}" \
    --output-dir "${pdf_raw_dir}" \
    --metadata-jsonl "${pdf_metadata_jsonl}"

  echo "[pipeline] extracting PDF figure features"
  "${PYTHON_BIN}" scripts/extract_pdf_figure_features.py \
    --pdf-dir "${pdf_raw_dir}" \
    --figure-image-dir "${figure_image_dir}" \
    --feature-dir "${pdf_feature_dir}" \
    --papers-metadata-path "${pdf_metadata_jsonl}" \
    --metadata-path "${pdf_annotations_jsonl}" \
    --model-name "${PDF_FEATURE_MODEL_NAME:-openai/clip-vit-base-patch32}" \
    --device "${DEVICE}"

  echo "[pipeline] merging annotations"
  local merge_inputs=("${crop_annotations_jsonl}" "${pdf_annotations_jsonl}")
  if [[ "${audio_as_text}" != "1" || "${include_audio_text_in_train}" == "1" ]]; then
    merge_inputs+=("${audio_annotations_for_merge}")
  fi
  "${PYTHON_BIN}" scripts/merge_jsonl.py \
    --inputs "${merge_inputs[@]}" \
    --output "${merged_annotations_jsonl}"

  echo "[pipeline] building training manifest"
  local manifest_args=(
    --annotations-jsonl "${merged_annotations_jsonl}"
    --output-jsonl "${final_train_jsonl}"
    --crop-feature-dir "${crop_output_root}/features"
    --pdf-feature-dir "${pdf_feature_dir}"
  )
  if [[ "${audio_as_text}" != "1" ]]; then
    manifest_args+=(--audio-feature-dir "${audio_feature_dir}")
  fi
  "${PYTHON_BIN}" scripts/build_train_manifest.py "${manifest_args[@]}"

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
  web)
    prepare_web
    ;;
  *)
    echo "[pipeline] unsupported MODE=${MODE}"
    echo "[pipeline] supported modes: sample, plantvillage, custom, web"
    exit 1
    ;;
esac
