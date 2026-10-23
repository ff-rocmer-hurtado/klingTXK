"""Mide cuánto cambia cada zona de un clip respecto al primer fotograma.

Uso: uv run python tools/motion_report.py output/prueba.native.mp4
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

# Zonas en fracciones del encuadre vertical (x0, y0, x1, y1), para la imagen 18.
REGIONS = {
    "alas derecha": (0.70, 0.05, 1.00, 0.45),
    "alas izquierda": (0.00, 0.05, 0.20, 0.45),
    "cara": (0.30, 0.05, 0.55, 0.25),
    "bufanda baja": (0.80, 0.45, 1.00, 0.70),
    "piernas": (0.35, 0.40, 0.70, 0.95),
}


def read_frames(path: str) -> np.ndarray:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
        capture_output=True,
        text=True,
        check=True,
    )
    width, height = (int(v) for v in probe.stdout.strip().split(","))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width).astype(np.float32)


def main() -> None:
    frames = read_frames(sys.argv[1])
    count, height, width = frames.shape
    first = frames[0]
    print(f"{sys.argv[1]}: {count} fotogramas")
    for name, (x0, y0, x1, y1) in REGIONS.items():
        box = (slice(int(y0 * height), int(y1 * height)), slice(int(x0 * width), int(x1 * width)))
        drift = np.abs(frames[:, box[0], box[1]] - first[box]).mean(axis=(1, 2))
        steps = np.abs(np.diff(frames[:, box[0], box[1]], axis=0)).mean(axis=(1, 2))
        print(f"  {name:15s} cambio máximo {drift.max():5.1f}   movimiento por fotograma {steps.mean():4.2f}")


if __name__ == "__main__":
    main()
