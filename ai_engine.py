"""
Y-Image - AI Inference Engine

This module handles GPU-accelerated image upscaling using Real-ESRGAN
and face restoration using GFPGAN.
"""
from __future__ import annotations

# CRITICAL: Monkey-patch torchvision compatibility BEFORE any basicsr imports
import sys
import types
import torch
import torchvision.transforms.functional as F

# Inject the missing functional_tensor module that basicsr tries to import
_functional_tensor = types.ModuleType('functional_tensor')
_functional_tensor.rgb_to_grayscale = F.rgb_to_grayscale
sys.modules['torchvision.transforms.functional_tensor'] = _functional_tensor

# Now safe to import the rest
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
from basicsr.archs.rrdbnet_arch import RRDBNet
from gfpgan import GFPGANer
from realesrgan import RealESRGANer

ProjectMode = Literal["general", "portrait", "anime"]
UpscaleMode = Literal[4, 9, 12, 16]

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

REALESRGAN_GENERAL_MODEL = MODELS_DIR / "RealESRGAN_x4plus.pth"
REALESRGAN_ANIME_MODEL = MODELS_DIR / "RealESRGAN_x4plus_anime_6B.pth"
GFPGAN_MODEL = MODELS_DIR / "GFPGANv1.4.pth"

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(slots=True)
class _ModelBundle:
    general: RealESRGANer
    anime: RealESRGANer
    face: GFPGANer


_MODEL_BUNDLE: _ModelBundle | None = None


def _ensure_models_exist() -> None:
    missing = [str(path.name) for path in (REALESRGAN_GENERAL_MODEL, REALESRGAN_ANIME_MODEL, GFPGAN_MODEL) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model weights: " + ", ".join(missing) + ". Place them in the models/ directory before running inference."
        )


def _load_models() -> _ModelBundle:
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE

    _ensure_models_exist()
    device = _device()

    # Create RRDB architectures for Real-ESRGAN
    general_arch = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4,
    )
    anime_arch = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=6,
        num_grow_ch=32,
        scale=4,
    )

    general = RealESRGANer(
        scale=4,
        model_path=str(REALESRGAN_GENERAL_MODEL),
        model=general_arch,
        tile=384,
        tile_pad=10,
        pre_pad=0,
        half=device == "cuda",
        device=device,
    )
    anime = RealESRGANer(
        scale=4,
        model_path=str(REALESRGAN_ANIME_MODEL),
        model=anime_arch,
        tile=384,
        tile_pad=10,
        pre_pad=0,
        half=device == "cuda",
        device=device,
    )
    
    face = GFPGANer(
        model_path=str(GFPGAN_MODEL),
        upscale=4,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )
    
    _MODEL_BUNDLE = _ModelBundle(general=general, anime=anime, face=face)
    return _MODEL_BUNDLE


def is_supported_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in VALID_IMAGE_EXTENSIONS


def process_image(input_path: str | Path, output_path: str | Path, mode: ProjectMode = "general", scale: UpscaleMode = 4) -> Path:
    bundle = _load_models()
    input_path = Path(input_path)
    output_path = Path(output_path)

    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image file: {input_path.name}")

    # Select upscaler based on mode
    if mode == "anime":
        upsampler = bundle.anime
    else:
        # Both 'general' and 'portrait' use the general x4plus model
        upsampler = bundle.general
    
    # Apply upscaling multiple times if scale > 4
    result_image = image
    if scale == 4:
        result_image, _ = upsampler.enhance(result_image, outscale=4)
    elif scale == 9:
        # Apply 4x upscaling, then use interpolation for 9x total
        result_image, _ = upsampler.enhance(result_image, outscale=4)
        h, w = result_image.shape[:2]
        target_h, target_w = int(image.shape[0] * 9), int(image.shape[1] * 9)
        result_image = cv2.resize(result_image, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    elif scale == 12:
        # Apply 4x upscaling twice for 16x, then resize down to 12x
        result_image, _ = upsampler.enhance(result_image, outscale=4)
        result_image, _ = upsampler.enhance(result_image, outscale=4)
        target_h, target_w = int(image.shape[0] * 12), int(image.shape[1] * 12)
        result_image = cv2.resize(result_image, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    elif scale == 16:
        # Apply 4x upscaling 2 times for 16x
        result_image, _ = upsampler.enhance(result_image, outscale=4)
        result_image, _ = upsampler.enhance(result_image, outscale=4)
    
    upscaled_image = result_image

    # Apply face restoration if in portrait mode
    if mode == "portrait":
        try:
            _, _, result_image = bundle.face.enhance(
                upscaled_image,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
                weight=0.5,
            )
        except Exception as e:
            import warnings
            warnings.warn(f"GFPGAN face restoration skipped: {e}. Using upscaled image.")
            result_image = upscaled_image

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result_image):
        raise IOError(f"Failed to write processed image: {output_path.name}")
    
    return output_path
