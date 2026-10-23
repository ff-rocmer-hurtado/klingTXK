"""Interfaz de línea de comandos de KlingTrix."""

from __future__ import annotations

import argparse
from pathlib import Path

from klingtrix.engine import download_models, models_ready, setup_engine
from klingtrix.job import describe, plan_job, run_job
from klingtrix.shot import MOTION_TEXT
from klingtrix.specs import PRESETS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="klingtrix",
        description="Anima una imagen a video vertical y lo exporta a 1080x1920.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="Clona el motor LTX-2 e instala sus dependencias")
    sub.add_parser("download", help="Baja solo los archivos del modelo que usa la generación (unos 38 GB)")
    sub.add_parser("ui", help="Abre la interfaz para elegir una imagen y generar el video")

    generate_parser = sub.add_parser("generate", help="Genera un video a partir de una imagen")
    generate_parser.add_argument("image", type=Path, help="Imagen de inicio (jpg, png o webp)")
    generate_parser.add_argument("--prompt", "-p", required=True, help="Qué ocurre en el clip")
    generate_parser.add_argument("--end", type=Path, default=None, help="Imagen de cierre, opcional")
    generate_parser.add_argument(
        "--motion",
        choices=sorted(MOTION_TEXT),
        default="auto",
        help="Amplitud del movimiento: auto, small, medium o large. Default: auto",
    )
    generate_parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="720",
        help="720 = 704x1280. 1080 = 1088x1920. Default: 720",
    )
    generate_parser.add_argument(
        "--seconds",
        type=float,
        default=5,
        help="Duración aproximada, entre 2 y 10. Se ajusta a la rejilla del modelo. Default: 5",
    )
    generate_parser.add_argument("--seed", type=int, default=None, help="Semilla. Sin este valor, es aleatoria")
    generate_parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="MP4 final de Instagram. Default: output/<imagen>.mp4",
    )
    generate_parser.add_argument(
        "--low-ram",
        action="store_true",
        help="Carga el modelo por bloques. En 1080 se activa solo",
    )
    generate_parser.add_argument("--no-audio", action="store_true", help="Exporta el video sin audio")
    return parser


def _cmd_generate(args: argparse.Namespace) -> None:
    try:
        job = plan_job(
            image=args.image,
            prompt=args.prompt,
            end=args.end,
            motion=args.motion,
            seconds=args.seconds,
            preset=args.preset,
            output=args.output,
            seed=args.seed,
            low_ram=args.low_ram,
            audio=not args.no_audio,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    print(describe(job))
    print(f"Exportación Instagram: 1080x1920 → {job.instagram}")
    if not models_ready():
        print("Primero descarga el modelo y el codificador de texto, unos 38 GB.")
    ready = run_job(job)
    print(f"Listo: {ready}")


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "setup":
        path = setup_engine()
        print(f"Motor listo en {path}")
        return
    if args.command == "download":
        path = download_models()
        print(f"Modelo listo en {path}")
        return
    if args.command == "generate":
        _cmd_generate(args)
        return
    if args.command == "ui":
        from klingtrix.ui import launch

        launch()
        return
    raise SystemExit(f"comando desconocido: {args.command}")


if __name__ == "__main__":
    main()
