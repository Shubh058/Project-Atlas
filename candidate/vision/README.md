# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Modular, non-blocking computer vision pipeline inside `candidate/vision/` that locates and segments an arbitrary plain-English object across **video files** (`--video`) and **live streams** (`--live` webcam, frame directory, or stream URL) through a shared `VisionPipeline.process_frame(frame, timestamp_ms, description)` API.

---

## Architecture Overview

- **[`grounder.py`](./grounder.py)** (`VisionGrounder`, `AsyncGrounderWorker`):
  - Pluggable semantic grounding supporting **OpenAI-compatible REST**, **Gemini REST**, pasted mock JSON (`--mock-grounding`), and offline prompt-aware color/spatial grounding (`--mode mock` / automatic fallback when `VISION_API_KEY` is unset).
  - Runs in a dedicated background daemon thread (`AsyncGrounderWorker`) with latest-frame-wins queueing so VLM network latency never blocks the per-frame segmentation loop.
- **[`segmenter_tracker.py`](./segmenter_tracker.py)** (`FastSegmenterTracker`, `extract_mask_geometry`, `VisionPipeline`):
  - Learns a dual-cue local foreground/background likelihood model (2D Hue-Saturation log-likelihood LUT + foreground-gated Lab Gaussian distance) plus a `32×32` normalized cross-correlation appearance template.
  - Cleans the binary mask with `MORPH_OPEN` + `MORPH_CLOSE` and `connectedComponentsWithStats`, rejects teleports/distractors, and extracts `centroid_px`, `centroid_norm`, `bbox`, `orientation_deg` (from second-order central image moments), `obb_points`, `area_px`, `area_pct`, and `displacement_px` / `velocity_px_s` directly from the binary mask.
  - Emits `LOST` (`area_px = 0`, no mask hallucination) when occluded or absent and re-acquires cleanly (`REACQUIRING → TRACKING`) on return.
- **[`runner.py`](./runner.py)**: Unified CLI and Python stream runner producing `out/tracks.jsonl` and `out/annotated.mp4` (plus optional `--preview` window).
- **[`test_and_benchmark.py`](./test_and_benchmark.py)**: Automated mask-geometry unit tests, end-to-end sample clip verification (`sample_clip.mp4`), live frame-directory test, and CPU FPS benchmark.

---

## Quick Setup (< 2 Minutes)

### 1. Install Dependencies (Python >= 3.10, CPU-only)
```powershell
py -m pip install -r candidate/vision/requirements.txt
```
*(Or `pip install -r candidate/vision/requirements.txt` if `python`/`pip` is on your PATH.)*

### 2. Run Automated Tests & CPU FPS Benchmark (Offline)
```powershell
py candidate/vision/test_and_benchmark.py
```
This verifies:
- Synthetic rotated-shape mask geometry (`centroid_err <= 0.01 px`, `angle_err <= 0.5°`, `area_err <= 0.102%`).
- End-to-end sample clip (`sample_clip.mp4`) including absence/re-entry (`TRACKING → REACQUIRING → LOST → TRACKING`), generating [`out/tracks.jsonl`](./out/tracks.jsonl) and [`out/annotated.mp4`](./out/annotated.mp4).
- Sustained CPU sampling rate at `640×480`: **110.32 FPS** (`avg = 9.064 ms`, `p95 = 11.104 ms`, well above the `15 FPS` target).

### 3. Run with Live Evaluator VLM/LLM API Key (Zero Code Edits)
Copy [`candidate/vision/.env.example`](./.env.example) to `candidate/vision/.env` or export environment variables in your shell:

```powershell
$env:VISION_API_URL = "https://api.openai.com/v1/chat/completions"   # or Gemini :generateContent URL
$env:VISION_API_KEY = "<evaluator-api-key>"
$env:VISION_MODEL   = "gpt-4o-mini"                                  # or gemini-2.5-flash
```

Then run against **either** a video file **or** a live stream:

```powershell
# Complete video file
py -m candidate.vision.runner --prompt "the red coffee mug" --video path/to/video.mp4

# Live webcam (index 0) with live preview window
py -m candidate.vision.runner --prompt "the silver wrench" --live 0 --preview

# Live sequential frame directory or HTTP/RTSP stream
py -m candidate.vision.runner --prompt "the person holding a backpack" --live path/to/frames_dir
```

*(Omit `VISION_API_KEY` or pass `--mode mock` to run offline; pass `--mock-grounding path/to/grounding.json` to test with pasted VLM JSON.)*
