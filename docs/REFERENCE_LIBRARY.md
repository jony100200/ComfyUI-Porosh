# Reference Library

Choose an approved local reference folder or an existing pack.json. Select explicit face, body, room, storyboard and voice authorities; optional outfit, hair, motion, style and object references are supported. Add relevant documents and shot instructions. Review the report for missing or ambiguous roles before generation. The package links existing files, rather than copying or uploading the entire folder.

Connect Package Image for a selected still, Package Voice for an existing recording or one audio stream (not speech synthesis), Package Motion for a bounded native video handle, and Package Prompt for an ordered draft. The storyboard-image stage requires face, body and room; the video-from-storyboard stage additionally requires storyboard. Connect the image references in the returned order. Select the appropriate label profile and review the draft before running the model.

Reference IDs and labels do not guarantee identity or action continuity. Multi-character scene state, environment-specific staging and model-specific visual conditioning need their own acceptance tests. This is a development feature; no automatic model downloads.
