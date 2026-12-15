# Porosh Prompt & Understanding

**Understand a reference and propose a prompt.**

## How to use
Connect an IMAGE. Set media kind to Video frames or Reference images. For a video set actual batch fps. For independent images use one role label per image. Choose task and Deterministic for evidence, Hybrid for evidence plus local vision model, or AI only for sampled-frame assistance. For AI enter your local OpenAI-compatible endpoint and model ID.

## What you get
Read result, evidence_json and status using PreviewAny before using any proposed prompt.

## Requirements and limits
AI modes require your own compatible endpoint. Samples are not continuous audio/video; deterministic mode does not recognize subjects.

Node ID: `KSPromptUnderstanding`. [Algorithm references](../NODE_ACKNOWLEDGMENTS.md).

## Reference Package shortcut
Connect Reference Package `package` to the optional `package` input, and Package Prompt `draft_prompt` and `reference_order` to `instruction` and `role_labels` respectively. Do not also connect an IMAGE batch. Package inputs select only the ordered still-image roles, preserve different aspect ratios and use the selected preview budget. The ordinary image/video batch route and manual newline-separated labels remain available. Hybrid and AI-only modes still require a compatible VLM endpoint for visual inputs; deterministic evidence does not establish identity or dialogue.

## Verbatim dialogue
For H3 Video prompt tasks, mark required utterances with `<d>...</d>` in the original instruction. The AI proposal is checked against the original ordered tagged utterances, including wording, punctuation and repetitions. A mismatch is reported in `dialogue_tags_match` and requires review. The proposed text is not silently changed. Untagged dialogue, speaker assignment and generated audio still require separate review; this check is not ASR or lip-sync verification.
