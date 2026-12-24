# Acknowledgments

Porosh is built with gratitude to the open-source maintainers, researchers, and community developers whose tools, libraries, models, and ideas helped make this toolkit possible. Thank you for sharing your work openly.

## Core Libraries & Ecosystem

- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** — Extension architecture, lazy execution, native datatypes, and compositor nodes.
- **[PyTorch](https://pytorch.org/)**, **[NumPy](https://numpy.org/)**, **[Pillow](https://python-pillow.org/)**, and **[OpenCV](https://opencv.org/)** — Core tensor, image, optical-flow, affine alignment, filtering, and computer-vision operations.
- **[FFmpeg](https://ffmpeg.org/)** — Streaming video decode, encoding, and audio packet preservation.
- **[OpenVINO](https://docs.openvino.ai/)** — Optional local detector and pose inference support.
- **[Tabler Icons](https://github.com/tabler/tabler-icons)** and **[Inter](https://rsms.me/inter/)** — Local sidebar icons and typography (see [TABLER_LICENSE.txt](web/icons/TABLER_LICENSE.txt) and [Inter-OFL.txt](Assets/fonts/Inter-OFL.txt)).
- **[VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)** — Video loading and saving integration in example workflows.

## Community Projects, References & Inspiration

- **[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)** — Community custom-node patterns and H3 chunked feed-forward compatibility.
- **[ComfyUI-Pixaroma](https://gitlab.com/pixaroma/ComfyUI-Pixaroma)** — Prompt and workflow UX inspiration.
- **[ComfyUI-ReaVideoBreakdown](https://github.com/benjiyaya/ComfyUI-ReaVideoBreakdown)** — Shot-analysis workflow ideas.
- **[ComfyUI-RefPacks](https://github.com/BExplains/ComfyUI-RefPacks)** — Reference-package interoperability ideas.
- **[MiniMax-H3-Prompt-Rewriter-ComfyUI](https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI)**, **[ComfyUI-QwenVL](https://github.com/1038lab/ComfyUI-QwenVL)**, and **[ComfyUI-Molmo2-H3](https://github.com/alisson-anjos/ComfyUI-Molmo2-H3)** — Prompt and encoder reference concepts.
- **[Goose](https://github.com/aardappel/goose)** and **[Kathamo](https://github.com/jony100200/Kathamo)** — Data-oriented bounded working-set and clean modular design principles.

## Optional Models & External Tools

- **[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)** and **[MiniMax-H3-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union)** — H3 prompt formatting, 24 fps frame lattice, and video conventions.
- **[AlphaAnything](https://github.com/WLuLi/AlphaAnything)** and **[PixelMatte](https://github.com/White-YC/pixelmatte)** — Optional generative alpha extraction and matte refinement adapters.
- **[OpenMMLab MMPose / RTMPose](https://github.com/open-mmlab/mmpose)** and **[RTMLib](https://github.com/Tau-J/rtmlib)** — Optional hand landmark model and SimCC decoding references.
- **[Intel Open Model Zoo](https://docs.openvino.ai/2023.3/omz_models_model_face_detection_retail_0004.html)** and **[Google MoveNet](https://www.tensorflow.org/hub/tutorials/movenet)** — Optional face detection, landmark, re-identification, and single-person pose models.

No third-party model weights are bundled with Porosh. All credits remain with their respective authors under their original licenses.
