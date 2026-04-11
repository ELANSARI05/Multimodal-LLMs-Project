# Training Data Recommendations

This project should train the adapters and projectors in stages instead of trying to learn everything from one mixed dataset.

## Recommended Hugging Face LLM

Start with:
- `Qwen/Qwen2.5-0.5B-Instruct`

Why:
- small enough for adapter-first experiments,
- instruction-tuned,
- easy to load with `transformers`,
- good fit for prefix-style multimodal fusion.

Official model card:
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

## What Data to Use

### 1. Crop image supervision

Best first image dataset:
- `mohanty/PlantVillage`

Why use it:
- large enough for a course project,
- agriculture-specific,
- includes healthy and diseased leaf images,
- good for building image-question-answer examples.

Official dataset card:
- https://huggingface.co/datasets/mohanty/PlantVillage

How to use it:
- map each image label to a short natural-language answer,
- generate simple instruction pairs such as:
  - prompt: "What disease symptoms match this leaf image?"
  - answer: "This image is consistent with tomato early blight."

### 2. PDF and figure grounding

Use your own collected agricultural PDFs as the main document source.

From them, create:
- text chunks,
- figure-caption pairs,
- table summaries,
- question-answer pairs grounded in the paper text.

This is the best way to make the system agriculture-specific beyond pure image classification.

### 3. Audio questions

For the baseline, do not train a complex audio understanding module first.

Use either:
- recorded spoken versions of your agriculture prompts,
- or a small set of TTS-generated spoken prompts based on the same text questions.

If you need a general ASR corpus reference, Common Voice is a standard option, but it is more useful for ASR support than for agriculture reasoning itself.

Reference dataset:
- https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0

## Recommended Training Order

### Stage 1
Train image projectors with:
- PlantVillage image features,
- short agriculture question-answer pairs.

### Stage 2
Train PDF-figure alignment with:
- your agricultural papers,
- extracted figures,
- captions and grounded answers.

### Stage 3
Add audio through:
- ASR transcripts first,
- optional audio feature projector later.

## Practical Local Data Format

The adapter training loop in this repo expects:
- a JSONL file with `prompt` and `answer`,
- optional precomputed feature tensor paths for each modality.

Example:

```json
{
  "prompt": "What disease symptoms match this leaf image?",
  "answer": "The image shows symptoms consistent with tomato early blight.",
  "crop_image_feature_path": "data/processed/features/crop_001.pt",
  "pdf_figure_feature_path": "data/processed/features/figure_014.pt",
  "audio_feature_path": "data/processed/features/audio_001.pt"
}
```

## Summary Recommendation

Use this combination:
- `Qwen/Qwen2.5-0.5B-Instruct` as the Hugging Face LLM,
- `mohanty/PlantVillage` for the first image-supervised stage,
- your own agricultural PDFs for grounded multimodal QA,
- recorded or generated spoken versions of the same prompts for audio support.
