"""ffmpeg-backed video decode/encode so we aren't limited by OpenCV's codec support.

ffmpeg handles essentially every common container/codec, and lets us preserve the
original audio track in the output (the old cv2-based tool always produced silent
video).
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np

T = TypeVar("T")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration_s: float
    frame_count: int
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(result.stdout)

    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])

    width = int(video_stream["width"])
    height = int(video_stream["height"])

    num, den = video_stream.get("avg_frame_rate", "0/1").split("/")
    fps = float(num) / float(den) if float(den or 0) else 0.0
    if not fps:
        num, den = video_stream.get("r_frame_rate", "25/1").split("/")
        fps = float(num) / float(den) if float(den or 0) else 25.0

    duration_s = float(info["format"].get("duration") or video_stream.get("duration") or 0.0)

    frame_count = int(video_stream.get("nb_frames") or 0)
    if not frame_count and duration_s and fps:
        frame_count = max(1, round(duration_s * fps))

    return VideoInfo(width=width, height=height, fps=fps, duration_s=duration_s,
                      frame_count=frame_count, has_audio=has_audio)


def iter_frames(path: str | Path, scale: float = 1.0) -> Iterator[np.ndarray]:
    """Yield HxWx3 uint8 RGB frames, optionally downscaled by `scale`."""
    info = probe(path)
    out_w, out_h = scaled_size(info.width, info.height, scale)

    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"scale={out_w}:{out_h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    frame_bytes = out_w * out_h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(out_h, out_w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    out_w = max(2, int(round(width * scale / 2)) * 2)
    out_h = max(2, int(round(height * scale / 2)) * 2)
    return out_w, out_h


_SENTINEL = object()


def prefetch(iterable: Iterable[T], buffer_size: int = 2) -> Iterator[T]:
    """Run `iterable` (e.g. ffmpeg frame decode) on a background thread.

    Lets decode of the next item overlap with whatever the consumer is doing
    with the current one (typically GPU inference), instead of the two
    running strictly back-to-back. `buffer_size` bounds how many decoded
    frames can queue up ahead of the consumer, keeping the extra RAM use
    fixed regardless of video length.
    """
    q: queue.Queue = queue.Queue(maxsize=buffer_size)

    def _produce() -> None:
        try:
            for item in iterable:
                q.put(item)
        except Exception as exc:  # noqa: BLE001 - propagated to the consumer below
            q.put(exc)
            return
        q.put(_SENTINEL)

    thread = threading.Thread(target=_produce, daemon=True)
    thread.start()
    try:
        while True:
            item = q.get()
            if item is _SENTINEL:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        thread.join(timeout=1)


class VideoWriter:
    """Encodes rawvideo RGB24 frames with ffmpeg, then muxes back the source audio."""

    def __init__(self, output_path: str | Path, width: int, height: int, fps: float,
                 source_for_audio: str | Path | None = None, include_audio: bool = True) -> None:
        self.output_path = Path(output_path)
        self.width = width
        self.height = height
        self.fps = fps or 25.0
        self.source_for_audio = source_for_audio
        self.include_audio = include_audio
        self._silent_path = self.output_path.with_name(f".{self.output_path.stem}_silent.mp4")

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(self.fps),
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(self._silent_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert self._proc.stdin is not None

    def write(self, frame: np.ndarray) -> None:
        assert frame.shape == (self.height, self.width, 3), (
            f"expected frame shape {(self.height, self.width, 3)}, got {frame.shape}"
        )
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        self._proc.stdin.close()
        self._proc.wait()

        has_audio = False
        if self.include_audio and self.source_for_audio is not None:
            try:
                has_audio = probe(self.source_for_audio).has_audio
            except (subprocess.CalledProcessError, StopIteration):
                has_audio = False

        if has_audio:
            mux_cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(self._silent_path),
                "-i", str(self.source_for_audio),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                str(self.output_path),
            ]
            subprocess.run(mux_cmd, check=True)
            self._silent_path.unlink(missing_ok=True)
        else:
            self._silent_path.replace(self.output_path)

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self._proc.stdin.close()
            self._proc.kill()
            self._silent_path.unlink(missing_ok=True)
