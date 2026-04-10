# Project Plan Index

This project plan is split into a small set of focused files for clarity.

## Files

1. [Project Overview](./docs/plan/01-project-overview.md)
2. [System Architecture](./docs/plan/02-system-architecture.md)
3. [Implementation Roadmap](./docs/plan/03-implementation-roadmap.md)

## Recommended Reading Order

1. Read the project overview first.
2. Read the system architecture next.
3. Use the implementation roadmap as the working checklist.

## Project Summary

The project is an agriculture-focused multi-input multimodal assistant that:
- does not use a pretrained multimodal LLM,
- uses a pretrained LLM plus separate vision and audio encoders,
- trains custom adapters or projection layers,
- handles PDFs as text, figures, tables, and metadata,
- supports crop images and audio questions,
- can optionally use retrieval grounding over agricultural documents.
