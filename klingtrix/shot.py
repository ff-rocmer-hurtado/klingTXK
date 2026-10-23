"""Reglas del plano: inicio, cierre, movimiento y límites de la imagen."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

MAX_IMAGE_BYTES = 50 * 1024 * 1024
MIN_SIDE = 300
MIN_ASPECT = 1 / 2.5
MAX_ASPECT = 2.5
MAX_PROMPT_CHARS = 3072
END_AREA_MIN = 0.8
END_AREA_MAX = 1.25

# En inglés: LTX se entrenó con descripciones en inglés.
MOTION_TEXT = {
    "auto": "",
    "small": "Subtle, gentle motion. The subject keeps the same pose and the framing barely changes.",
    "medium": "Clear, continuous motion. The subject stays recognizable.",
    "large": "Wide, energetic motion. The subject may move across the frame.",
}


def compose_prompt(prompt: str, motion: str, has_end: bool) -> str:
    """Arma el prompt local. La frase de amplitud es una aproximación, no el control de Vidu."""
    if motion not in MOTION_TEXT:
        raise ValueError(f"amplitud desconocida: {motion}")
    parts = [prompt.strip()]
    if MOTION_TEXT[motion]:
        parts.append(MOTION_TEXT[motion])
    if has_end:
        parts.append("The clip starts on the first image and ends on the last image.")
    text = " ".join(part for part in parts if part)
    if len(text) > MAX_PROMPT_CHARS:
        raise ValueError(f"el prompt queda en {len(text)} caracteres; el máximo es {MAX_PROMPT_CHARS}")
    return text


def check_frame(width: int, height: int, size_bytes: int, label: str) -> None:
    if size_bytes > MAX_IMAGE_BYTES:
        raise ValueError(f"{label}: la imagen pasa de 50 MB")
    if min(width, height) < MIN_SIDE:
        raise ValueError(f"{label}: el lado corto tiene que medir al menos {MIN_SIDE} px")
    aspect = width / height
    if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
        raise ValueError(f"{label}: la relación de aspecto tiene que estar entre 1:2.5 y 2.5:1")


def check_end_area(start: tuple[int, int], end: tuple[int, int]) -> None:
    start_px = start[0] * start[1]
    end_px = end[0] * end[1]
    ratio = start_px / end_px
    if ratio < END_AREA_MIN or ratio > END_AREA_MAX:
        raise ValueError(
            "el inicio y el cierre tienen que tener un tamaño parecido: "
            f"la relación de píxeles es {ratio:.2f} y tiene que quedar entre {END_AREA_MIN} y {END_AREA_MAX}"
        )


def read_frame(path: Path, label: str) -> tuple[int, int]:
    if not path.is_file():
        raise ValueError(f"no encuentro {label}: {path}")
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError(f"{label} tiene que ser jpg, png o webp")
    with Image.open(path) as image:
        width, height = image.size
    check_frame(width, height, path.stat().st_size, label)
    return width, height
