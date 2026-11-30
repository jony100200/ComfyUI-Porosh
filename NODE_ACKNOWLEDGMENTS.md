# Node-by-node acknowledgments

Original KS implementations use the following upstream APIs, algorithms and optional assets; these are references, not claims of upstream forks or measured production quality. No trained model is bundled.

## KSRegionCrop
- Purpose: Image region selection.
- Acknowledgment: KS original crop geometry; optional Intel Open Model Zoo face-detection-retail-0004 and PyTorch interpolation.
- Sources: <https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html>; <https://docs.openvino.ai/2023.3/omz_models_model_face_detection_retail_0004.html>
- Limit: Manual mode needs no weights; automatic mode needs compatible OpenVINO detector. Single image.

## KSRegionStitch
- Purpose: Legacy image stitch.
- Acknowledgment: KS original ellipse/rectangle feathering and compositing; conventional smoothstep and PyTorch tensor operations.
- Sources: <https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html>
- Limit: Compatibility only; prefer selective stitch for new workflows.

## KSPoseCrop
- Purpose: Pose-based image region proposal.
- Acknowledgment: KS original geometry and confidence screening using Google MoveNet SinglePose, executed through OpenVINO.
- Sources: <https://www.tensorflow.org/hub/tutorials/movenet>; <https://docs.openvino.ai/2025/openvino-workflow/model-preparation/convert-model-tensorflow-lite.html>
- Limit: Single person, not a hand/finger or motion correction model.

## KSSelectiveStitch
- Purpose: Selective image repair.
- Acknowledgment: KS original ROI size/sharpness rule and inherited KSRegionStitch; ComfyUI native lazy execution.
- Sources: <https://docs.comfy.org/custom-nodes/backend/lazy_evaluation>; <https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html>
- Limit: Threshold is heuristic; review-only default.

## KSCandidateGate
- Purpose: Image repair candidate review.
- Acknowledgment: KS original boundary and native Laplacian variance checks; standard Laplacian operator.
- Sources: <https://docs.opencv.org/4.x/d5/db5/tutorial_laplace_operator.html>
- Limit: Not semantic quality or anatomy detection; candidate already computed.

## KSCharacterReferenceCompare
- Purpose: Fictional character reference comparison.
- Acknowledgment: KS original alignment/comparison orchestration; Intel Open Model Zoo landmarks and face-reidentification models; OpenCV affine alignment.
- Sources: <https://docs.openvino.ai/2023.3/omz_models_model_landmarks_regression_retail_0009.html>; <https://docs.openvino.ai/2023.3/omz_models_model_face_reidentification_retail_0095.html>; <https://docs.opencv.org/4.x/>
- Limit: Optional local models; scores are not an identity verdict.

## KSHandLandmarks
- Purpose: Hand landmark inspection.
- Acknowledgment: KS original preprocessing/overlay and SimCC decoding integration; OpenMMLab RTMPose Hand5 and RTMLib raw export references.
- Sources: <https://github.com/open-mmlab/mmpose>; <https://github.com/Tau-J/rtmlib>; <https://arxiv.org/abs/2208.10040>
- Limit: Optional compatible ONNX; not anatomy or finger count verification.

## KSVideoManualRegion
- Purpose: Manual video mask.
- Acknowledgment: KS original normalized rectangular mask using PyTorch.
- Sources: <https://pytorch.org/docs/stable/torch.html>
- Limit: Static rectangle; not tracking.

## KSVideoCharacterCrop
- Purpose: Video crop.
- Acknowledgment: KS original fixed union crop, context padding and aspect-preserving resizing using supplied masks and PyTorch.
- Sources: <https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html>
- Limit: Not a tracker; separate subject masks supplied by caller.

## KSVideoCharacterStitch
- Purpose: Video region compositing.
- Acknowledgment: KS original inward feather, per-frame resizing and mask-preserving compositing using PyTorch.
- Sources: <https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html>
- Limit: Identical frame counts required; no motion reconstruction.

## KSMotionInspector
- Purpose: Motion screening.
- Acknowledgment: KS original motion report built on Gunnar Farneback optical flow via OpenCV.
- Sources: <https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html>
- Limit: Flags motion and appearance anomalies; no anatomy verdict.

## KSDeterministicEnhance
- Purpose: Model-free resize and sharpen.
- Acknowledgment: KS original bounded luminance detail residual, conventional unsharp masking and OpenCV Lanczos4.
- Sources: <https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html>; <https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html>
- Limit: Cannot restore missing semantic details; output RAM budget.

## KSAdaptiveRegion
- Purpose: Distance-aware mask weighting.
- Acknowledgment: KS original short-side mask size weighting with smoothstep and temporal smoothing; uses externally provided masks.
- Sources: <https://numpy.org/doc/stable/>
- Limit: Does not track people or skip computation by itself.

## KSReviewedRepairGate
- Purpose: Lazy reviewed video switch.
- Acknowledgment: KS original reviewed selection using ComfyUI native lazy input API.
- Sources: <https://docs.comfy.org/custom-nodes/backend/lazy_evaluation>
- Limit: Manual decision; only saves work if no other output demands candidate.

## KSTemporalRepairBlend
- Purpose: Temporal repair residual blending.
- Acknowledgment: KS original residual blending with forward/backward Farneback consistency and photometric screening; OpenCV flow and remapping.
- Sources: <https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html>; <https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html>
- Limit: Experimental; occlusion/fast motion can still fail. Supply unweighted candidate or account for repeated mask weighting.

## KSPromptPrepare
- Purpose: Literal, image and H3 base-video prompt preparation.
- Acknowledgment: KS deterministic formatter; H3 base-video section names follow MiniMax's official prompt guide. No language model, prompt rewriting or reference-to-video authoring is implemented.
- Sources: <https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md>
- Limit: User supplies content, dialogue and shot descriptions. Use literal mode for prestructured prompts and reference-to-video.

## KSReferenceFolder
- Purpose: Load one ordered reference and optional text sidecar from the ComfyUI input directory.
- Acknowledgment: KS implementation using Pillow, NumPy, Python pathlib and ComfyUI IMAGE conventions. Existing RefPacks is a separate integration candidate, not the source of this implementation.
- Sources: <https://pillow.readthedocs.io/>; <https://docs.comfy.org/custom-nodes/backend/datatypes>; <https://github.com/BExplains/ComfyUI-RefPacks>
- Limit: Still images only; zero-based lexicographic index; no multi-reference identity binding, latent pack or automatic queue.

## KSResolutionPlan
- Purpose: Choose pixel-bounded dimensions and H3 frame counts; estimate dense RGB and mask storage.
- Acknowledgment: KS dimension and duration planner; H3 frame lattice and 24 fps convention are model constraints from MiniMax H3 ecosystem. KS exact byte arithmetic and bounded working-set planning, inspired by Goose.
- Sources: <https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union>; <https://huggingface.co/MiniMaxAI/MiniMax-H3>; <https://github.com/aardappel/goose>
- Limit: Geometry advisor only, not a VRAM estimator; H3 preset caps at 345 frames (14.375 seconds), short requests snap to supported counts. Float32 dense media storage only; not total inference memory or an admission guarantee.

## KSPromptUnderstanding
- Purpose: Deterministic media evidence, hybrid prompt preparation, or AI endpoint assistance.
- Acknowledgment: New lightweight KS implementation informed by KS-RupayanFlow shared endpoint and evidence architecture, ReaVideoBreakdown shot analysis, Pixaroma prompt UX, H3 model prompt conventions, and OpenCV histogram and image operations. No community implementation code copied. Data-oriented bounded sampling inspired by Goose. Extended with OpenCV sparse Lucas-Kanade tracking and robust affine RANSAC; KS shot-aware sampling and named reference labels.
- Sources: <https://github.com/benjiyaya/ComfyUI-ReaVideoBreakdown>; <https://gitlab.com/pixaroma/ComfyUI-Pixaroma>; <https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI>; <https://github.com/1038lab/ComfyUI-QwenVL>; <https://github.com/alisson-anjos/ComfyUI-Molmo2-H3>; <https://docs.opencv.org/4.x/>; <https://github.com/aardappel/goose>; <https://github.com/jony100200/Kathamo>; <https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html>; <https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html>
- Limit: Measured image-plane motion is not proof of physical camera motion; sampled frames cannot establish continuous motion, audio or semantic facts. Named reference labels are user-supplied. Actual model quality, resource savings and UI qualification remain pending.
