"""Gradio app: upload an image or video, get a DepthPro depth map back."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from mdevc import video as video_io
from mdevc.depth import COLORMAPS, colorize_depth, get_estimator, select_device

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

COLORMAP_CHOICES = list(COLORMAPS.keys())


def _device_banner() -> str:
    device = select_device()
    if device.type == "cuda":
        return f"Running on **GPU** ({device.type}) — video processing should be fast."
    return (
        "Running on **CPU** (no CUDA/MPS GPU detected). Image estimation works fine, but "
        "video will be slow: DepthPro always processes each frame at a fixed 1536x1536 "
        "resolution internally, so on CPU expect on the order of a minute *per frame* "
        "regardless of the input video's resolution. Use \"Process every Nth frame\" on the "
        "Video tab to make long clips tractable on CPU — skipped frames reuse the last "
        "computed depth map."
    )


def process_image(image: Image.Image | None, colormap: str):
    if image is None:
        raise gr.Error("Please upload an image.")

    estimator = get_estimator()
    depth_m, focal_length_px = estimator.estimate(image)
    depth_rgb = colorize_depth(depth_m, colormap)

    finite = depth_m[np.isfinite(depth_m)]
    near_m, far_m = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
    info_lines = [
        f"Nearest point: {near_m:.2f} m",
        f"Farthest point: {far_m:.2f} m",
    ]
    if focal_length_px is not None:
        info_lines.append(f"Estimated focal length: {focal_length_px:.1f} px")

    return Image.fromarray(depth_rgb), "\n".join(info_lines)


def process_video(
    video_path: str | None,
    colormap: str,
    layout: str,
    scale: float,
    frame_stride: int,
    include_audio: bool = True,
    progress: gr.Progress = gr.Progress(),
):
    if video_path is None:
        raise gr.Error("Please upload a video.")

    frame_stride = max(1, int(frame_stride))
    estimator = get_estimator()
    info = video_io.probe(video_path)
    out_w, out_h = video_io.scaled_size(info.width, info.height, scale)
    write_w = out_w * 2 if layout == "Side-by-side" else out_w

    output_path = OUTPUT_DIR / f"depth_{uuid.uuid4().hex[:8]}.mp4"

    total = info.frame_count or 1
    compute_start = time.time()
    compute_count = 0
    last_depth_rgb: np.ndarray | None = None

    with video_io.VideoWriter(
        output_path, write_w, out_h, info.fps,
        source_for_audio=video_path, include_audio=include_audio,
    ) as writer:
        frames = video_io.prefetch(video_io.iter_frames(video_path, scale=scale))
        for i, frame in enumerate(frames):
            if last_depth_rgb is None or i % frame_stride == 0:
                depth_m, _ = estimator.estimate(Image.fromarray(frame))
                last_depth_rgb = colorize_depth(depth_m, colormap)
                compute_count += 1
                status = "computed"
            else:
                status = "held"

            out_frame = np.hstack([frame, last_depth_rgb]) if layout == "Side-by-side" else last_depth_rgb
            writer.write(out_frame)

            elapsed = time.time() - compute_start
            avg = elapsed / compute_count
            remaining_computed = max(0, (total - (i + 1)) // frame_stride)
            eta = remaining_computed * avg
            progress((i + 1) / total, desc=f"frame {i + 1}/{total} ({status}) — ETA {eta:.0f}s")

    return str(output_path)


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="mdevc — DepthPro depth estimation") as demo:
        gr.Markdown("# mdevc — monocular depth estimation")
        gr.Markdown(_device_banner())

        with gr.Tabs():
            with gr.Tab("Image"):
                with gr.Row():
                    with gr.Column():
                        image_input = gr.Image(type="pil", label="Input image")
                        image_colormap = gr.Dropdown(COLORMAP_CHOICES, value="inferno", label="Colormap")
                        image_button = gr.Button("Estimate depth", variant="primary")
                    with gr.Column():
                        image_output = gr.Image(type="pil", label="Depth map")
                        image_info = gr.Markdown()

                image_button.click(
                    process_image,
                    inputs=[image_input, image_colormap],
                    outputs=[image_output, image_info],
                )

            with gr.Tab("Video"):
                with gr.Row():
                    with gr.Column():
                        video_input = gr.Video(label="Input video")
                        video_colormap = gr.Dropdown(COLORMAP_CHOICES, value="inferno", label="Colormap")
                        video_layout = gr.Radio(
                            ["Depth only", "Side-by-side"], value="Depth only", label="Output layout"
                        )
                        video_scale = gr.Slider(
                            0.25, 1.0, value=1.0, step=0.05,
                            label="Downscale factor (output resolution/detail; DepthPro resizes "
                                  "every frame internally so this does not speed up inference)",
                        )
                        video_stride = gr.Slider(
                            1, 15, value=1, step=1,
                            label="Process every Nth frame (the real speed lever on CPU — "
                                  "skipped frames reuse the last computed depth map)",
                        )
                        video_audio = gr.Checkbox(value=True, label="Include original audio")
                        video_button = gr.Button("Estimate depth", variant="primary")
                    with gr.Column():
                        video_output = gr.Video(label="Depth video")

                video_button.click(
                    process_video,
                    inputs=[
                        video_input, video_colormap, video_layout, video_scale,
                        video_stride, video_audio,
                    ],
                    outputs=[video_output],
                )

    return demo


def main() -> None:
    demo = build_interface()
    demo.queue().launch(inbrowser=True, show_error=True)


if __name__ == "__main__":
    main()
