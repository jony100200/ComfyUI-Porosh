# Local text writing and short-film workflow

## Start
Open workflows/12_Write_and_Save_Short_Film.json in ComfyUI after installing/reloading this version of Porosh. Set the Local LLM Connection node to the URL of an already-running local OpenAI-compatible server (Twarok/llama.cpp or another compatible service). The default localhost:1234/v1 is an example, not an assumption that a model is loaded. Select the exact model ID returned by that server; leave blank only if exactly one model is listed. No model is downloaded or loaded by the ComfyUI node. Authentication, if the service requires it, uses the existing KS_ASSISTANT_API_KEY environment variable. Only localhost and explicit private LAN addresses are accepted.

## Nodes
- Local LLM Connection: validates the URL and resolves a model ID; returns a reusable connection handle.
- Write Text / Short Film: enter a brief, exact runtime, creative direction, and optionally a previous draft. Short film mode returns a readable script, structured scene JSON and status. Checks consecutive scene IDs, per-scene duration 1–15 seconds, exact total runtime, named speakers and required fields. Review narrative, timing and continuity yourself; valid JSON is not a guarantee of cinematic quality. Increment revision to request a fresh draft without changing other inputs.
- Scene Prompt: select scene by 1-based index, extract video prompt, dialogue and duration. Connect to a compatible prompt input or save it separately.
- Save Text: save a connected STRING to ComfyUI output/porosh_text as UTF-8 TXT, MD or JSON. Never overwrites; adds numeric suffix. JSON is validated before saving. Output node shows saved draft and file path; no video generated. Increment save_revision to save again without changing upstream text.

For arbitrary prose or a single prompt, select Free text and wire only the text output to Save Text. Do not leave the structured JSON/scene selection branch enabled in Free text mode. To write manually, use existing Prompt Prepare in literal mode, then connect its string to Save Text. To revise a previous draft, paste it into the brief/direction or connect a string to previous_text. Review the saved draft, copy or edit text and increment revision for another generation. No automatic generation of subsequent videos.

## Testing status
12 tests passed, including loopback HTTP, component validation and complete six-node canvas conversion/execution against a fixture. The server fixture exercises actual request/response serialization and text export, not actual model intelligence. Live Twarok/Qwen4 completion and browser rendering still pending. This is a lightweight text/network task; reuse the existing Python bridge, no Rust performance claim. Native Rust processing remains appropriate where measured compute bottlenecks justify it.
