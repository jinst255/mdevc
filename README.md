# mdevc — Monocular Depth Estimation Video Converter

Upload an image or a video and get back a depth map, powered by
[Apple DepthPro](https://huggingface.co/apple/DepthPro) (via the
`apple/DepthPro-hf` checkpoint, the Hugging Face `transformers`-native port).
DepthPro predicts true **metric** depth (meters) and estimates focal length
from a single image — no camera metadata required.

![mdevc demo: a house photo next to its predicted depth map, with distance and focal length estimates](docs/demo.png)

## Features

- **Images** — JPG, PNG, BMP, TIFF, WebP. Get a colorized depth map plus the
  estimated near/far distance (in meters) and focal length.
- **Video** — MP4, MOV, AVI, MKV, WebM, M4V, WMV, FLV. Choose a colormap,
  depth-only or side-by-side output, and a frame-stride option to trade
  temporal detail for speed. The original audio track is preserved.
- Runs on CPU, CUDA, or Apple Silicon (MPS) — auto-detected.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe` on your `PATH` (used for all video decode/encode, so
  the app isn't limited by OpenCV's codec support, and the output video keeps
  the original audio track)
- A CUDA or MPS GPU is strongly recommended for video. DepthPro always
  processes each frame at a fixed 1536x1536 resolution internally (input
  resolution doesn't change that), so on CPU-only machines expect on the
  order of a minute *per frame*. Use the "process every Nth frame" option on
  the Video tab to make longer clips tractable on CPU.

## Setup

```bash
uv sync
```

The first run downloads the DepthPro weights (~1.9 GB) from the Hugging Face
Hub and caches them locally.

## Run

```bash
uv run mdevc
```

This opens a local Gradio app with an Image tab and a Video tab.

## Project layout

```
src/mdevc/
  depth.py    # DepthPro model loading + per-frame metric depth inference
  video.py    # ffmpeg-based frame decode/encode + audio muxing
  formats.py  # supported image/video extensions
  app.py      # Gradio UI
```
