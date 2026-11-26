"""Prepara y llama al motor LTX-2 MLX."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from klingtrix.specs import GEMMA, MODEL, MODEL_FILES

ENGINE_REPO = "https://github.com/dgrauet/ltx-2-mlx.git"
PYTHON = "/opt/homebrew/bin/python3.12"


def project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        manifest = parent / "pyproject.toml"
        if manifest.is_file() and 'name = "klingtrix"' in manifest.read_text(encoding="utf-8"):
            return parent
    return Path.cwd()


def engine_dir() -> Path:
    return project_root() / "engine" / "ltx-2-mlx"


def cache_dir() -> Path:
    path = project_root() / ".cache" / "huggingface"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_dir() -> Path:
    return project_root() / "models" / MODEL.split("/")[-1]


def engine_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["HF_HOME"] = str(cache_dir())
    env["HF_HUB_CACHE"] = str(cache_dir() / "hub")
    return env


def _hub_ref(repo: str) -> Path:
    folder = "models--" + repo.replace("/", "--")
    return cache_dir() / "hub" / folder / "refs" / "main"


def local_commit(repo: str) -> str | None:
    if repo == MODEL:
        download = model_dir() / ".cache" / "huggingface" / "download"
        for meta in sorted(download.glob("*.metadata")):
            line = meta.read_text(encoding="utf-8").splitlines()
            if line and line[0].strip():
                return line[0].strip()
    ref = _hub_ref(repo)
    if ref.is_file():
        text = ref.read_text(encoding="utf-8").strip()
        return text or None
    return None


def summarize_update(name: str, local: str | None, remote: str) -> tuple[str, bool]:
    if not local:
        return f"{name}: no está descargado", True
    if local == remote:
        return f"{name}: al día ({local[:8]})", False
    return f"{name}: hay una versión nueva ({local[:8]} → {remote[:8]})", True


@dataclass(frozen=True)
class UpdateReport:
    text: str
    outdated: bool


def check_updates() -> UpdateReport:
    """Compara las copias locales con Hugging Face, sin descargar archivos."""
    engine = engine_dir()
    if not (engine / ".venv").is_dir():
        setup_engine()
    video_local = local_commit(MODEL) or "-"
    gemma_local = local_commit(GEMMA) or "-"
    script = (
        "import sys\n"
        "from huggingface_hub import HfApi\n"
        "api = HfApi()\n"
        "for repo in sys.argv[1:]:\n"
        "    print(api.model_info(repo).sha)\n"
    )
    completed = subprocess.run(
        [str(engine / ".venv" / "bin" / "python"), "-c", script, MODEL, GEMMA],
        env=engine_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "sin respuesta"
        raise RuntimeError(detail)
    remote = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(remote) != 2:
        raise RuntimeError("Hugging Face no devolvió las dos versiones")
    lines = []
    outdated = False
    for name, local, current in (
        ("Video", None if video_local == "-" else video_local, remote[0]),
        ("Texto", None if gemma_local == "-" else gemma_local, remote[1]),
    ):
        line, changed = summarize_update(name, local, current)
        lines.append(line)
        outdated = outdated or changed
    return UpdateReport("\n".join(lines), outdated)


def models_ready() -> bool:
    folder = model_dir()
    names = [name for name in MODEL_FILES if "*" not in name]
    return all((folder / name).is_file() for name in names)


def download_models() -> Path:
    """Baja solo los archivos del modo destilado y el codificador de texto."""
    engine = engine_dir()
    if not (engine / ".venv").is_dir():
        setup_engine()
    destination = model_dir()
    destination.mkdir(parents=True, exist_ok=True)
    script = (
        "import sys\n"
        "from huggingface_hub import snapshot_download\n"
        "repo, local, gemma, *patterns = sys.argv[1:]\n"
        "snapshot_download(repo, local_dir=local, allow_patterns=patterns)\n"
        "snapshot_download(gemma)\n"
    )
    completed = subprocess.run(
        [str(engine / ".venv" / "bin" / "python"), "-c", script, MODEL, str(destination), GEMMA, *MODEL_FILES],
        env=engine_env(),
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"la descarga del modelo terminó con código {completed.returncode}")
    return destination


def python_bin() -> str:
    if Path(PYTHON).is_file():
        return PYTHON
    found = shutil.which("python3.12")
    if found:
        return found
    return "3.12"


def setup_engine() -> Path:
    destination = engine_dir()
    if not (destination / "pyproject.toml").is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", ENGINE_REPO, str(destination)],
            check=True,
        )
    if shutil.which("uv") is None:
        raise SystemExit("uv no está instalado")
    subprocess.run(
        ["uv", "sync", "--python", python_bin()],
        cwd=destination,
        check=True,
    )
    return destination


def build_generate_command(
    *,
    engine: Path,
    image: Path,
    end_image: Path | None,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    output: Path,
    seed: int | None,
    low_ram: bool,
    audio: bool,
) -> list[str]:
    command = [
        "uv",
        "run",
        "--project",
        str(engine),
        "--python",
        python_bin(),
        "ltx-2-mlx",
        "generate",
        "--prompt",
        prompt,
        "--image",
        str(image),
        "0",
        "1.0",
        "--distilled",
        "--model",
        str(model_dir()),
        "--gemma",
        GEMMA,
        "--height",
        str(height),
        "--width",
        str(width),
        "--frames",
        str(frames),
        "--frame-rate",
        "24",
        "--output",
        str(output),
    ]
    if end_image is not None:
        command.extend(["--image", str(end_image), "last", "1.0"])
    if seed is not None:
        command.extend(["--seed", str(seed)])
    if low_ram:
        command.append("--low-ram")
    if not audio:
        command.append("--no-audio")
    return command


_STEP_LINE = re.compile(r"Denoising(?: \([^)]*\))?:.*\d+\s*/\s*\d+|\[estimate\]")


def _emit_progress(buffer: str, on_output: Callable[[str], None]) -> str:
    """Entrega cada línea ya cerrada y, si hace falta, la barra que aún no tiene salto de línea.

    tqdm reescribe la misma línea con un retorno de carro y no pone un salto
    hasta el paso siguiente. Esa línea ya trae el ``3/8``; esperarla no aporta
    nada y la barra se quedaría atrás.
    """
    pieces = re.split(r"[\r\n]", buffer)
    pending = pieces.pop()
    for piece in pieces:
        text = piece.strip()
        if text:
            on_output(text)
    current = pending.strip()
    if current and _STEP_LINE.search(current):
        on_output(current)
    return pending


def _stream_lines(process: subprocess.Popen[bytes], on_output: Callable[[str], None]) -> None:
    """Lee en cuanto el motor escribe.

    ``stdout.read(4096)`` del buffer de Python espera a llenar esos bytes o a
    que el proceso termine. Con eso la barra se quedaba en 1% toda la
    generación. ``os.read`` devuelve lo que ya está escrito y se bloquea
    hasta el próximo texto: no hace sondeo ni trabajo extra en el modelo.
    """
    assert process.stdout is not None
    fd = process.stdout.fileno()
    buffer = ""
    try:
        while True:
            try:
                raw = os.read(fd, 4096)
            except OSError:
                break
            if not raw:
                break
            buffer = _emit_progress(buffer + raw.decode("utf-8", errors="replace"), on_output)
        tail = buffer.strip()
        if tail:
            on_output(tail)
    finally:
        process.stdout.close()


def generate(
    *,
    image: Path,
    end_image: Path | None,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    output: Path,
    seed: int | None,
    low_ram: bool,
    audio: bool,
    on_output: Callable[[str], None] | None = None,
    process_holder: dict[str, subprocess.Popen[bytes]] | None = None,
) -> None:
    engine = engine_dir()
    if not (engine / ".venv").is_dir():
        setup_engine()
    if not models_ready():
        download_models()

    output.parent.mkdir(parents=True, exist_ok=True)
    command = build_generate_command(
        engine=engine,
        image=image,
        end_image=end_image,
        prompt=prompt,
        width=width,
        height=height,
        frames=frames,
        output=output,
        seed=seed,
        low_ram=low_ram,
        audio=audio,
    )
    env = engine_env()
    env["PYTHONUNBUFFERED"] = "1"
    if on_output is None:
        completed = subprocess.run(command, cwd=engine, env=env, check=False)
        if completed.returncode != 0:
            raise SystemExit(f"el motor terminó con código {completed.returncode}")
        return

    process = subprocess.Popen(
        command,
        cwd=engine,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if process_holder is not None:
        process_holder["process"] = process
    try:
        _stream_lines(process, on_output)
    finally:
        code = process.wait()
    if code != 0:
        raise SystemExit(f"el motor terminó con código {code}")
