# System Architecture

## Architecture Summary

Build the system from pretrained unimodal components plus team-built multimodal fusion.

Use:
- a pretrained LLM for reasoning and generation,
- a pretrained vision encoder for crop images and PDF figures,
- a pretrained ASR model or audio encoder for spoken questions,
- custom adapters or projection layers to map non-text inputs into the LLM space.

## High-Level Flow

1. Parse PDFs into text, figures, tables, and metadata.
2. Convert text into LLM tokens.
3. Convert images into visual embeddings.
4. Convert audio into either text via ASR or audio embeddings.
5. Train projection layers or adapters for image and audio features.
6. Fuse projected non-text features with text input.
7. Generate the final answer with the LLM.
8. Optionally add retrieval over PDF text and figures for grounding.

## Block Diagram

```text
PDF Text ------------------------------> Text Tokens ---------\
PDF Figures -> Vision Encoder -> Adapter/Projector ----------+--> Fusion --> LLM --> Answer
Crop Image  -> Vision Encoder -> Adapter/Projector ----------/
Audio Input -> ASR or Audio Encoder -> Adapter/Projector ----/
```

## Modality Handling

### Text pathway
- user typed questions,
- extracted PDF text,
- captions,
- metadata,
- table summaries.

### Vision pathway
- crop images,
- field images,
- figures extracted from PDFs,
- charts and diagrams from papers.

### Audio pathway

Recommended baseline:
- audio question -> ASR -> text -> LLM

Advanced version:
- audio waveform -> audio encoder -> audio projector -> LLM

## Recommended Fusion Strategy

Start with:
- frozen LLM,
- frozen vision encoder,
- frozen ASR or audio encoder,
- train only the projector or adapter layers.

This is the safest first version.

## Adapters to Build

### Image projector
- takes image encoder output,
- maps features to the LLM hidden size,
- inserts projected features as tokens or hidden states.

### Audio projector
- optional for the first phase,
- maps audio features to the LLM hidden size,
- useful only if you go beyond ASR-only audio handling.

### Fusion module

Start simple:
- linear layer or small MLP projector,
- concatenation or inserted multimodal tokens.

Improve later if needed:
- cross-attention,
- learnable query tokens,
- Q-Former-like bridge.

## Retrieval Position in the Architecture

Retrieval is optional but useful.

Use it for:
- PDF text chunks,
- figure captions,
- table summaries.

Why it helps:
- lowers the amount of knowledge the model must memorize,
- makes updates easier when adding new papers,
- improves grounding and citations.

## Recommended Baseline Ladder

### Baseline 1
Typed text question + PDF text only

### Baseline 2
Typed text question + crop image + custom image projector

### Baseline 3
Typed or spoken question + PDF text + figure + crop image

### Final target
Typed or spoken question + PDF text + PDF figures + crop image + optional retrieval grounding

## Compute Strategy

To keep the project feasible:
- freeze most backbones,
- train adapters first,
- use small batches,
- use quantization if needed,
- keep the crop scope narrow.
