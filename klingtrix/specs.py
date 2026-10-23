"""Resoluciones y duraciones que el modelo acepta."""

from __future__ import annotations

FRAME_RATE = 24
MIN_SECONDS = 2
MAX_SECONDS = 10

# Ancho y alto múltiplos de 64 (pipeline de dos etapas).
PRESETS: dict[str, tuple[int, int]] = {
    "720": (704, 1280),
    "1080": (1088, 1920),
}

INSTAGRAM_SIZE = (1080, 1920)

MODEL = "dgrauet/ltx-2.3-mlx-q8"
GEMMA = "mlx-community/gemma-3-12b-it-4bit"

# Solo lo que carga el modo destilado. El repositorio completo pesa 87.5 GB.
MODEL_FILES = [
    "*.json",
    "transformer-distilled-1.1.safetensors",
    "connector.safetensors",
    "vae_encoder.safetensors",
    "vae_decoder.safetensors",
    "audio_vae.safetensors",
    "vocoder.safetensors",
    "spatial_upscaler_x2_v1_1.safetensors",
]


def frames_for_seconds(seconds: float) -> int:
    """Fotogramas en la rejilla 8k+1 más cercana a ``seconds`` a 24 fps."""
    if seconds <= 0:
        raise ValueError("la duración tiene que ser mayor que 0")
    target = round(seconds * FRAME_RATE)
    k = max(1, round((target - 1) / 8))
    return 8 * k + 1


def duration_seconds(frames: int) -> float:
    return frames / FRAME_RATE
