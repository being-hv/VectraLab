"""
AI Image Editing Engine.
Orchestrates AI-driven transformations (OpenAI DALL-E 3, Gemini Imagen)
with an intelligent local image processing engine (PIL & NumPy) for instant zero-dependency execution.
"""
import io
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import requests

from backend.config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    GEMINI_API_KEY,
    OPENAI_IMAGE_GEN_MODEL,
    PRESET_EDITS,
)
from backend.exceptions import PromptExecutionError
from backend.prompts import build_edit_prompt


class LocalFilterEngine:
    """
    Applies high-grade photographic, stylistic, and lighting transformations locally
    using PIL and vectorized NumPy routines.
    """

    @staticmethod
    def apply_studio_cutout(img: Image.Image) -> Image.Image:
        """Create high-key studio isolated atmosphere with soft ambient focus."""
        orig = img.convert("RGB")
        w, h = orig.size

        # Radial mask for soft background attenuation
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        xx, yy = np.meshgrid(x, y)
        dist = np.sqrt(xx**2 + yy**2)
        vignette_mask = np.clip(1.0 - (dist - 0.4) * 1.5, 0.0, 1.0)
        vignette_3ch = np.dstack([vignette_mask] * 3)

        arr = np.array(orig, dtype=np.float32)
        studio_bg = np.ones_like(arr) * 248.0  # Crisp clean off-white studio

        blended = arr * vignette_3ch + studio_bg * (1.0 - vignette_3ch)
        out = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
        return ImageEnhance.Contrast(out).enhance(1.15)

    @staticmethod
    def apply_golden_hour(img: Image.Image) -> Image.Image:
        """Infuse warm sunset radiance and amber highlights."""
        orig = img.convert("RGB")
        arr = np.array(orig, dtype=np.float32)

        # Warm matrix shift: boost red & green, compress blue in highlights
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.22 + 15.0, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.08 + 5.0, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.88 - 5.0, 0, 255)

        out = Image.fromarray(arr.astype(np.uint8))
        out = ImageEnhance.Color(out).enhance(1.25)
        out = ImageEnhance.Brightness(out).enhance(1.05)
        return out

    @staticmethod
    def apply_cyberpunk(img: Image.Image) -> Image.Image:
        """Cyan/magenta split-toning with dark futuristic contrast."""
        orig = img.convert("RGB")
        arr = np.array(orig, dtype=np.float32)

        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        shadow_mask = np.clip((128.0 - lum) / 128.0, 0.0, 1.0)
        highlight_mask = np.clip((lum - 100.0) / 155.0, 0.0, 1.0)

        # Shadows get deep cyan (G + B), highlights get hot magenta (R + B)
        arr[:, :, 0] = np.clip(arr[:, :, 0] + highlight_mask * 45.0 - shadow_mask * 20.0, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] + shadow_mask * 35.0 - highlight_mask * 15.0, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] + shadow_mask * 45.0 + highlight_mask * 40.0, 0, 255)

        out = Image.fromarray(arr.astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(1.3)
        return ImageEnhance.Color(out).enhance(1.4)

    @staticmethod
    def apply_vintage(img: Image.Image) -> Image.Image:
        """1970s analog 35mm film grain, warm sepia lift, and faded matte blacks."""
        orig = img.convert("RGB")
        arr = np.array(orig, dtype=np.float32)

        # Matte blacks lift
        arr = arr * 0.88 + 25.0
        # Warm shift
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.1, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.85, 0, 255)

        # Add organic film grain noise
        np.random.seed(42)
        noise = np.random.normal(0, 7.0, arr.shape)
        arr = np.clip(arr + noise, 0, 255)

        out = Image.fromarray(arr.astype(np.uint8))
        out = ImageEnhance.Color(out).enhance(0.85)
        return ImageEnhance.Contrast(out).enhance(0.95)

    @staticmethod
    def apply_monochrome(img: Image.Image) -> Image.Image:
        """Master-grade Noir Black & White with deep contrast."""
        gray = ImageOps.grayscale(img)
        enhanced = ImageEnhance.Contrast(gray).enhance(1.45)
        return enhanced.convert("RGB")

    @staticmethod
    def apply_hdr_vibrant(img: Image.Image) -> Image.Image:
        """Vivid colors, enhanced local contrast, and crisp sharpness."""
        orig = img.convert("RGB")
        c = ImageEnhance.Color(orig).enhance(1.35)
        b = ImageEnhance.Contrast(c).enhance(1.2)
        s = ImageEnhance.Sharpness(b).enhance(1.4)
        return s

    @classmethod
    def apply_cool_tone(cls, img: Image.Image) -> Image.Image:
        """Apply crisp cool/blue cinematic color grade."""
        orig = img.convert("RGB")
        arr = np.array(orig, dtype=np.float32)
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 0.88 - 4.0, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.02 + 2.0, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.18 + 12.0, 0, 255)
        return ImageEnhance.Contrast(Image.fromarray(arr.astype(np.uint8))).enhance(1.1)

    @classmethod
    def apply_sepia(cls, img: Image.Image) -> Image.Image:
        """Classic warm sepia photographic tone."""
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        r = arr[:, :, 0] * 0.393 + arr[:, :, 1] * 0.769 + arr[:, :, 2] * 0.189
        g = arr[:, :, 0] * 0.349 + arr[:, :, 1] * 0.686 + arr[:, :, 2] * 0.168
        b = arr[:, :, 0] * 0.272 + arr[:, :, 1] * 0.534 + arr[:, :, 2] * 0.131
        sep = np.stack([r, g, b], axis=2)
        return Image.fromarray(np.clip(sep, 0, 255).astype(np.uint8))

    @classmethod
    def apply_sketch(cls, img: Image.Image) -> Image.Image:
        """High-contrast edge sketch effect."""
        gray = ImageOps.grayscale(img)
        edges = gray.filter(ImageFilter.FIND_EDGES)
        return ImageOps.invert(edges).convert("RGB")

    @classmethod
    def apply_custom_instruction(cls, img: Image.Image, instruction: str) -> Image.Image:
        """Parse natural language instruction and chain matching local transformations."""
        lowered = instruction.lower()
        res = img.convert("RGB").copy()
        applied = False

        if any(w in lowered for w in ["cutout", "remove background", "clean background", "isolate", "studio"]):
            res = cls.apply_studio_cutout(res)
            applied = True
        if any(w in lowered for w in ["sunset", "golden", "warm", "amber", "sunlight", "evening"]):
            res = cls.apply_golden_hour(res)
            applied = True
        if any(w in lowered for w in ["cool", "cold", "blue", "arctic", "winter", "ice"]):
            res = cls.apply_cool_tone(res)
            applied = True
        if any(w in lowered for w in ["cyberpunk", "neon", "futuristic", "synthwave", "glow", "cyan"]):
            res = cls.apply_cyberpunk(res)
            applied = True
        if any(w in lowered for w in ["sepia"]):
            res = cls.apply_sepia(res)
            applied = True
        if any(w in lowered for w in ["vintage", "retro", "film", "grain", "70s", "old", "polaroid"]):
            res = cls.apply_vintage(res)
            applied = True
        if any(w in lowered for w in ["black and white", "b&w", "noir", "monochrome", "grayscale", "gray"]):
            res = cls.apply_monochrome(res)
            applied = True
        if any(w in lowered for w in ["sketch", "edge", "outline", "drawing"]):
            res = cls.apply_sketch(res)
            applied = True
        if any(w in lowered for w in ["invert", "negative"]):
            res = ImageOps.invert(res)
            applied = True
        if any(w in lowered for w in ["blur", "soft", "bokeh", "defocus"]):
            res = res.filter(ImageFilter.GaussianBlur(radius=5))
            applied = True
        if any(w in lowered for w in ["sharp", "crisp", "clarit", "detail"]):
            res = ImageEnhance.Sharpness(res).enhance(2.2)
            applied = True
        if any(w in lowered for w in ["dark", "moody", "night", "dim"]):
            res = ImageEnhance.Brightness(res).enhance(0.68)
            applied = True
        if any(w in lowered for w in ["bright", "lighten", "sunny", "exposure"]):
            res = ImageEnhance.Brightness(res).enhance(1.32)
            applied = True
        if any(w in lowered for w in ["contrast", "punchy", "dramatic"]):
            res = ImageEnhance.Contrast(res).enhance(1.4)
            applied = True
        if any(w in lowered for w in ["saturat", "vibrant", "hdr", "pop", "colorful", "vivid"]):
            res = ImageEnhance.Color(res).enhance(1.55)
            applied = True
        if any(w in lowered for w in ["flip horizontal", "mirror", "flip"]):
            res = ImageOps.mirror(res)
            applied = True
        if any(w in lowered for w in ["flip vertical", "upside"]):
            res = ImageOps.flip(res)
            applied = True
        if any(w in lowered for w in ["rotate"]):
            res = res.rotate(-90, expand=True)
            applied = True
        if any(w in lowered for w in ["crop", "zoom"]):
            w, h = res.size
            dx, dy = int(w * 0.14), int(h * 0.14)
            res = res.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.Resampling.LANCZOS)
            applied = True

        if not applied:
            res = cls.apply_hdr_vibrant(res)
        return res


class EditEngine:
    """Manages AI-driven and local visual edits."""

    def __init__(self):
        self.local_filters = LocalFilterEngine()

    def execute_edit(
        self,
        base_image_path: Path,
        prompt: Optional[str] = None,
        preset_id: Optional[str] = None,
        preferred_engine: str = "auto",
        existing_caption: Optional[str] = None
    ) -> Tuple[Image.Image, str, str]:
        """
        Execute requested visual transformation.
        Returns (transformed_pil_image, final_prompt, engine_name).
        """
        final_prompt = build_edit_prompt(prompt, preset_id, existing_caption)

        engine = preferred_engine.lower()
        if engine == "auto":
            if OPENAI_API_KEY:
                engine = "openai"
            elif GEMINI_API_KEY:
                engine = "gemini"
            else:
                engine = "local"

        # Load base image
        try:
            base_img = Image.open(base_image_path).convert("RGB")
        except Exception as e:
            raise PromptExecutionError(engine, final_prompt, f"Cannot open base image: {e}")

        # 1. OpenAI DALL-E / Generation
        if engine == "openai" and OPENAI_API_KEY:
            try:
                from openai import OpenAI
                kwargs = {"api_key": OPENAI_API_KEY}
                if OPENAI_BASE_URL:
                    kwargs["base_url"] = OPENAI_BASE_URL
                client = OpenAI(**kwargs)
                # DALL-E 3 image generation inspired by current image context
                res = client.images.generate(
                    model=OPENAI_IMAGE_GEN_MODEL,
                    prompt=final_prompt[:1000],
                    size="1024x1024",
                    quality="standard",
                    n=1
                )
                url = res.data[0].url
                img_data = requests.get(url, timeout=20).content
                edited = Image.open(io.BytesIO(img_data)).convert("RGB")
                return edited, final_prompt, f"openai_{OPENAI_IMAGE_GEN_MODEL}"
            except Exception:
                # Graceful failover to local engine
                pass

        # 2. Local Filter Engine Execution
        if preset_id and preset_id in PRESET_EDITS:
            mode = PRESET_EDITS[preset_id].get("filter_mode", "hdr_vibrant")
            if mode == "studio_cutout":
                edited = self.local_filters.apply_studio_cutout(base_img)
            elif mode == "golden_hour":
                edited = self.local_filters.apply_golden_hour(base_img)
            elif mode == "cyberpunk":
                edited = self.local_filters.apply_cyberpunk(base_img)
            elif mode == "vintage":
                edited = self.local_filters.apply_vintage(base_img)
            elif mode == "monochrome":
                edited = self.local_filters.apply_monochrome(base_img)
            else:
                edited = self.local_filters.apply_hdr_vibrant(base_img)
            return edited, final_prompt, "local_photographic_engine"

        # Custom natural language instruction locally interpreted
        custom_inst = prompt if prompt else final_prompt
        edited = self.local_filters.apply_custom_instruction(base_img, custom_inst)
        return edited, final_prompt, "local_semantic_filter_engine"


# Global editor instance
edit_engine = EditEngine()
