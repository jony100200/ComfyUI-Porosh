# Porosh Prompt & Understanding

**Understand a reference and propose a prompt.**

## How to use
Connect an IMAGE. Set media kind to Video frames or Reference images. For a video set actual batch fps. For independent images use one role label per image. Choose task and Deterministic for evidence, Hybrid for evidence plus local vision model, or AI only for sampled-frame assistance. For AI enter your local OpenAI-compatible endpoint and model ID.

## What you get
Read result, evidence_json and status using PreviewAny before using any proposed prompt.

## Requirements and limits
AI modes require your own compatible endpoint. Samples are not continuous audio/video; deterministic mode does not recognize subjects.

Node ID: `KSPromptUnderstanding`. [Algorithm references](../NODE_ACKNOWLEDGMENTS.md).
