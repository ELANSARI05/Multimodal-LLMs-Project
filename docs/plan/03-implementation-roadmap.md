# Implementation Roadmap

## Phase 0. Define the use case

Deliver:
- one-paragraph problem statement,
- one target user profile,
- one exact list of supported inputs,
- one list of 10 example questions.

Decide:
- 1 to 3 crops only,
- disease-focused or broader plant-health use case,
- ASR-only audio first or learned audio adapter later,
- retrieval optional or included in the final version.

## Phase 1. Data collection

Collect:
- 20 to 50 agricultural PDFs,
- extracted figures and charts,
- 200 to 1000 crop images depending on team capacity,
- 50 to 200 audio question samples,
- optional manually written QA pairs grounded in the documents.

Store metadata:
- document title,
- source URL,
- page number,
- crop type,
- disease or condition label,
- figure number,
- transcript text,
- modality type,
- task label.

Rules:
- choose clean sources,
- keep licensing and citation data,
- keep the first dataset small and high quality,
- record which documents support which question types.

## Phase 2. Preprocessing

### PDF preprocessing
- extract text by page,
- extract figures,
- detect captions,
- preserve tables or summarize them as text,
- remove repeated headers and footers.

### Image preprocessing
- resize consistently,
- normalize inputs,
- preserve crop and disease labels,
- align crop images and PDF figures under the same metadata format.

### Audio preprocessing
- standardize sample rate,
- trim silence,
- store transcripts if using ASR,
- align audio files with text intent labels when possible.

## Phase 3. Encoder integration

Build:
- text encoding pipeline for the LLM,
- vision feature extraction pipeline,
- audio transcription or audio feature extraction pipeline.

Recommended order:
1. Text first.
2. Vision second.
3. Audio third.

## Phase 4. Adapter and fusion development

Build:
- image projector,
- optional audio projector,
- simple fusion module.

Recommended order:
1. Build image projector first.
2. Make text + image work.
3. Add PDFs through parsed text and figures.
4. Add audio via ASR.
5. Add raw-audio adapter only if time remains.

## Phase 5. Multimodal training data

Create samples such as:
- text question + crop image -> answer,
- PDF figure + caption + question -> answer,
- audio question transcript + retrieved text -> answer,
- PDF text + crop image + question -> answer.

Start with:
- 200 to 1000 multimodal instruction samples,
- manually verified labels,
- short answer format,
- source references when possible.

## Phase 6. Optional retrieval grounding

If you include retrieval, use it over:
- PDF text chunks,
- figure captions,
- table summaries.

Recommendation:
- optional for the first baseline,
- strongly recommended for the final version.

## Phase 7. Full answer pipeline

1. Receive text, audio, image, or any combination.
2. Transcribe or encode audio.
3. Parse or retrieve PDF evidence if needed.
4. Encode image inputs.
5. Project non-text features into the LLM space.
6. Fuse features with text input.
7. Generate answer.
8. Return answer with evidence or source trace.

## Phase 8. Evaluation

Benchmark categories:
- text-only agriculture QA,
- image-based disease questions,
- PDF figure understanding,
- audio-question understanding,
- text + image questions,
- audio + text questions,
- full multi-input questions.

Key comparisons:
- text only vs text + image,
- typed question vs spoken question,
- ASR-only audio vs learned audio adapter,
- no retrieval vs retrieval,
- frozen backbones + trained adapters vs deeper tuning.

Metrics:
- answer correctness,
- grounding quality,
- image usefulness,
- ASR quality if used,
- multimodal gain over text-only baseline,
- latency.

## Timeline

### Week 1
- choose crops and scope,
- define supported inputs,
- collect initial PDFs, images, and audio,
- set up the repo structure.

### Week 2
- build PDF parsing,
- build image preprocessing,
- build audio preprocessing or ASR,
- prepare metadata files.

### Week 3
- integrate the LLM text pathway,
- integrate the vision encoder,
- test image features,
- test audio transcription.

### Week 4
- build the image projector,
- train the first text + image baseline,
- evaluate on a small manual set.

### Week 5
- integrate PDF figures and text,
- create multimodal training samples,
- improve fusion and prompting.

### Week 6
- add retrieval grounding if included,
- add audio input to the full pipeline,
- compare typed vs spoken question handling.

### Week 7
- run ablations,
- fix disease-confusion failures,
- polish the UI and source display.

### Week 8
- finalize experiments,
- finish the report and slides,
- record the demo.

## Team Split

### Member 1
Data collection and preprocessing

### Member 2
Vision and audio integration

### Member 3
Adapters, fusion, and training

### Member 4
UI and pipeline integration

### Member 5
Evaluation and reporting

## Biggest Risks

### Too many modalities at once
Mitigation:
- start with text + image,
- treat audio as ASR first,
- add retrieval later.

### Alignment does not train well
Mitigation:
- freeze backbones,
- train a simple projector first,
- use small clean labeled examples.

### PDF parsing is noisy
Mitigation:
- choose clean papers first,
- use OCR only when needed,
- inspect extracted figures and captions manually.

### Compute is limited
Mitigation:
- use smaller models,
- freeze most modules,
- train only adapters,
- limit the crop scope.
