"""Prepara y ejecuta una generación."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from klingtrix.engine import generate, project_root
from klingtrix.export import export_instagram
from klingtrix.shot import check_end_area, compose_prompt, read_frame
from klingtrix.specs import FRAME_RATE, MAX_SECONDS, MIN_SECONDS, PRESETS, duration_seconds, frames_for_seconds


@dataclass(frozen=True)
class Job:
    image: Path
    end: Path | None
    prompt: str
    motion: str
    width: int
    height: int
    frames: int
    seconds: float
    instagram: Path
    native: Path
    low_ram: bool
    audio: bool
    seed: int | None


def plan_job(
    *,
    image: Path,
    prompt: str,
    end: Path | None = None,
    motion: str = "auto",
    seconds: float = 5,
    preset: str = "720",
    output: Path | None = None,
    seed: int | None = None,
    low_ram: bool = False,
    audio: bool = True,
) -> Job:
    image = image.expanduser().resolve()
    end = end.expanduser().resolve() if end is not None else None
    start_size = read_frame(image, "inicio")
    if end is not None:
        check_end_area(start_size, read_frame(end, "cierre"))
    if preset not in PRESETS:
        raise ValueError(f"resolución desconocida: {preset}")
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise ValueError(f"en esta Mac la duración queda entre {MIN_SECONDS} y {MAX_SECONDS} segundos")

    width, height = PRESETS[preset]
    frames = frames_for_seconds(seconds)
    if output is None:
        instagram = project_root() / "output" / f"{image.stem}.mp4"
    else:
        instagram = output.expanduser().resolve()
        if instagram.suffix.lower() != ".mp4":
            instagram = instagram.with_suffix(".mp4")

    return Job(
        image=image,
        end=end,
        prompt=compose_prompt(prompt, motion, end is not None),
        motion=motion,
        width=width,
        height=height,
        frames=frames,
        seconds=duration_seconds(frames),
        instagram=instagram,
        native=instagram.with_name(f"{instagram.stem}.native.mp4"),
        low_ram=low_ram or preset == "1080" or seconds > 5,
        audio=audio,
        seed=seed,
    )


def run_job(
    job: Job,
    *,
    on_output: Callable[[str], None] | None = None,
    process_holder: dict[str, subprocess.Popen[bytes]] | None = None,
) -> Path:
    generate(
        image=job.image,
        end_image=job.end,
        prompt=job.prompt,
        width=job.width,
        height=job.height,
        frames=job.frames,
        output=job.native,
        seed=job.seed,
        low_ram=job.low_ram,
        audio=job.audio,
        on_output=on_output,
        process_holder=process_holder,
    )
    if on_output is not None:
        on_output("[klingtrix] exporting")
    export_instagram(job.native, job.instagram, audio=job.audio)
    return job.instagram


def describe(job: Job) -> str:
    end = str(job.end) if job.end is not None else "ninguno"
    audio = "sí" if job.audio else "no"
    memory = " Carga el modelo por bloques." if job.low_ram else ""
    return (
        f"Inicio: {job.image}\n"
        f"Cierre: {end}\n"
        f"Movimiento: {job.motion}\n"
        f"Audio: {audio}\n"
        f"Generación: {job.width}x{job.height}, {job.frames} fotogramas, "
        f"{job.seconds:.2f}s a {FRAME_RATE} fps.{memory}"
    )
