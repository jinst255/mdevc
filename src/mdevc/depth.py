"""DepthPro model loading and inference."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import DepthProForDepthEstimation, DepthProImageProcessor

CHECKPOINT = "apple/DepthPro-hf"

COLORMAPS: dict[str, int | None] = {
    "grayscale": None,
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "magma": cv2.COLORMAP_MAGMA,
}


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DepthEstimator:
    """Thin wrapper around the DepthPro model for metric depth inference."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or select_device()
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        if self.device.type == "cuda":
            # DepthPro always resizes each frame to a fixed 1536x1536 internally, so every
            # inference call has identical tensor shapes — the exact case cuDNN's autotuner
            # is built for. It benchmarks conv algorithms once on the first frame and reuses
            # the fastest one afterward, which matters most for video (many same-shape calls).
            torch.backends.cudnn.benchmark = True

        self.processor = DepthProImageProcessor.from_pretrained(CHECKPOINT)
        self.model = DepthProForDepthEstimation.from_pretrained(
            CHECKPOINT, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()

        if self.device.type == "cuda":
            # cuDNN 9's backend plugin libraries (libcudnn_cnn.so.9 etc.) are lazily
            # dlopen'd on the first conv call. Force that one-time load to happen here,
            # synchronously on the main thread right after the model is built, rather
            # than letting it happen implicitly on whichever thread handles the first
            # real request — Gradio's queue workers, CUDA event-handler threads, and
            # BLAS thread pools are all active by that point, and racing cuDNN's lazy
            # plugin load against them is what caused intermittent
            # "Invalid handle. Cannot load symbol cudnnGetVersion" aborts.
            self.estimate(Image.new("RGB", (64, 64)))

    @torch.inference_mode()
    def estimate(self, image: Image.Image) -> tuple[np.ndarray, float | None]:
        """Run depth estimation on a single PIL image.

        Returns (depth_meters, focal_length_px) where depth_meters is a
        float32 HxW array matching the input image's height/width.
        """
        image = ImageOps.exif_transpose(image)
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device)
                  for k, v in inputs.items()}

        outputs = self.model(**inputs)
        post_processed = self.processor.post_process_depth_estimation(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]

        depth_m = post_processed["predicted_depth"].float().cpu().numpy()
        focal_length_px = post_processed.get("focal_length")
        if focal_length_px is not None:
            focal_length_px = float(focal_length_px)
        return depth_m, focal_length_px


@lru_cache(maxsize=1)
def get_estimator() -> DepthEstimator:
    """Process-wide singleton so the (large) model is only loaded once."""
    return DepthEstimator()


def colorize_depth(depth_m: np.ndarray, colormap: str = "inferno") -> np.ndarray:
    """Normalize a metric depth map to a viewable RGB uint8 image.

    Nearer surfaces are rendered brighter. Normalization is per-frame
    (min/max of the given array), matching how the previous tool visualized
    relative depth.
    """
    depth = depth_m.astype(np.float32)
    finite = np.isfinite(depth)
    if not finite.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)

    # DepthPro assigns very large depth (e.g. ~10000m) to low-confidence/sky
    # pixels. Normalizing against the raw min/max would crush all real
    # foreground variation into a sliver near 0, so clip to a robust
    # (1st-99th percentile) range instead.
    d_min, d_max = np.percentile(depth[finite], [1, 99])
    span = d_max - d_min
    if span <= 1e-6:
        normalized = np.zeros_like(depth)
    else:
        normalized = (depth - d_min) / span
    normalized = np.clip(normalized, 0.0, 1.0)

    # Nearer (smaller metric depth) -> brighter.
    inverted = (1.0 - normalized)
    gray = (inverted * 255.0).astype(np.uint8)

    cv2_map = COLORMAPS.get(colormap)
    if cv2_map is None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    colored_bgr = cv2.applyColorMap(gray, cv2_map)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
