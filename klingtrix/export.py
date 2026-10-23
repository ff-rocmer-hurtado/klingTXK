"""Escala el clip nativo al 9:16 de Instagram."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from klingtrix.specs import INSTAGRAM_SIZE


def export_command(source: Path, destination: Path, *, audio: bool) -> list[str]:
    width, height = INSTAGRAM_SIZE
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vf",
        f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}",
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "medium",
    ]
    if audio:
        command.extend(["-map", "0:a?", "-c:a", "aac", "-b:a", "192k"])
    else:
        command.append("-an")
    command.extend(["-movflags", "+faststart", str(destination)])
    return command


def export_instagram(source: Path, destination: Path, *, audio: bool = True) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg no está instalado")

    destination.parent.mkdir(parents=True, exist_ok=True)
    command = export_command(source, destination, audio=audio)
    command[0] = ffmpeg
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"ffmpeg terminó con código {completed.returncode}")
