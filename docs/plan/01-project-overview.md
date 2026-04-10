# Project Overview

## Title

**Agricultural Multi-Input Multimodal Assistant**

## Problem Statement

Design an agriculture-aware assistant that combines document text, figures, crop images, and audio questions to answer crop-health and plant-disease questions with grounded multimodal reasoning.

## Main Design Choice

This project does not use a pretrained multimodal LLM.

Instead, it uses:
- a pretrained language model,
- a pretrained vision encoder,
- a pretrained audio encoder or ASR model,
- custom-trained adapters or projection layers built by the team.

## Supported Inputs

- typed text questions,
- agricultural PDFs,
- crop and field images,
- audio questions from users.

## Important Clarification

PDF is not a modality by itself. A PDF contains:
- text,
- figures,
- tables,
- layout structure.

So the system should first parse each PDF into those parts.

## Core Objectives

The final system should be able to:
- ingest agricultural PDFs and parse them into usable content,
- process crop images,
- accept audio questions,
- combine multiple inputs in one reasoning pipeline,
- answer agriculture questions about disease symptoms, pests, plant stress, and treatment evidence,
- optionally ground answers in retrieved scientific sources,
- show which inputs influenced the answer.

## Scope

### Minimum viable product
- Upload agricultural PDFs.
- Extract PDF text and figures.
- Accept a crop image.
- Accept an audio question and convert it into usable input.
- Build a custom image adapter and audio adapter into the LLM.
- Generate answers from text + image + audio-derived input.

### Strong version
- Add figure-caption alignment.
- Add table summarization.
- Add optional retrieval from document chunks.
- Compare text-only, image-only, and multi-input performance.
- Build a small manually labeled benchmark.

### Out of scope
- training a large language model from scratch,
- training a large vision encoder from scratch,
- training a full frontier multimodal model end to end,
- collecting a massive web-scale dataset.

## Recommended Use Case

**Crop Disease and Plant Health Multi-Input Assistant**

Example questions:
- What disease symptoms match this leaf image?
- What do the papers say about yellowing and fungal spots in tomato leaves?
- What figure in the PDFs compares powdery mildew and rust symptoms?
- What does the user ask in the audio question, and what evidence supports the answer?
- What intervention is described in the papers for this condition?

## Success Criteria

The project is successful if:
- it meaningfully uses multiple modalities,
- it includes a custom multimodal alignment module built by the team,
- it works on agriculture-specific tasks,
- it shows improvement over a text-only or image-only baseline,
- it clearly explains which design choices worked and which did not.

## Immediate Decisions

Decide these first:

1. Choose 1 to 3 crops and one exact disease-focused use case.
2. Decide whether audio will be ASR-only at first or include a learned audio adapter later.
3. Decide whether retrieval will be optional only for the final stage or included earlier.
