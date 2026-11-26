"""Interfaz local para elegir una imagen y ver el video cuando está listo."""

from __future__ import annotations

import html
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import gradio as gr

from klingtrix.engine import check_updates, download_models, models_ready, project_root
from klingtrix.job import Job, plan_job, run_job
from klingtrix.progress import GenerationProgress
from klingtrix.shot import MOTION_TEXT
from klingtrix.specs import PRESETS

PREVIEW_HEIGHT = 200
MAX_COPIES = 10

PAGE_CSS = """
.preview-row img,
.preview-row video,
.preview-row canvas {
  max-height: 200px !important;
  object-fit: contain !important;
}
.preview-row .image-container,
.preview-row .video-container,
.preview-row .wrap {
  max-height: 240px !important;
  overflow: hidden !important;
}
.klingtrix-progress-label {
  display: flex;
  justify-content: space-between;
  font-size: 13px;
  margin-bottom: 6px;
}
.klingtrix-progress-track {
  height: 12px;
  border-radius: 999px;
  background: #4a4a4a;
  overflow: hidden;
}
.klingtrix-progress-fill {
  height: 100%;
  background: #ff7a18;
}
"""


def _as_path(value: str | None) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return Path(text)


def progress_markup(fraction: float, label: str) -> str:
    percent = round(max(0.0, min(1.0, fraction)) * 100)
    safe = html.escape(label)
    return (
        '<div class="klingtrix-progress">'
        f'<div class="klingtrix-progress-label"><span>{safe}</span><span>{percent}%</span></div>'
        '<div class="klingtrix-progress-track">'
        f'<div class="klingtrix-progress-fill" style="width:{percent}%"></div>'
        "</div></div>"
    )


def wants_audio(value: bool | str | None) -> bool:
    if isinstance(value, str):
        return value.strip().lower() != "sin audio"
    return bool(value)


_job_lock = threading.RLock()
_job_running = False
_job_cancel = threading.Event()
_job_process: subprocess.Popen[bytes] | None = None
_job_token = 0
_queue: list[Job] = []
_live_status = "Elige una imagen y pulsa Generar."
_live_video: str | None = None
_live_bar = progress_markup(0, "En espera")
_live_busy = False
_live_fraction = 0.0
_live_label = "En espera"
_last_poll: tuple[str, str, bool, str, str | None] | None = None
_active_output: str | None = None
_tracker = GenerationProgress()
_job_started = ""


def begin_job() -> bool:
    """Reserva la generación. Falla si ya hay una en curso."""
    global _job_running
    with _job_lock:
        if _job_running:
            return False
        _job_running = True
        _job_cancel.clear()
        return True


def finish_job() -> None:
    global _job_running, _job_process
    with _job_lock:
        _job_running = False
        _job_process = None


def clear_queue() -> None:
    with _job_lock:
        _queue.clear()


def _describe_queue() -> str:
    if not _queue:
        return "La cola está vacía."
    lines = []
    for index, job in enumerate(_queue, start=1):
        audio = "sin audio" if not job.audio else "con audio"
        lines.append(f"{index}. {job.instagram.name} · {round(job.seconds)} s · {audio}")
    return "En espera:\n" + "\n".join(lines)


def describe_queue() -> str:
    with _job_lock:
        return _describe_queue()


def queue_waiting() -> bool:
    with _job_lock:
        return bool(_queue)


def stage_jobs(jobs: list[Job]) -> tuple[str, int | None, Job | None]:
    """Mete videos en la cola. Si no hay otro en curso, devuelve el primero."""
    global _job_running, _job_token
    with _job_lock:
        _queue.extend(jobs)
        if _job_running:
            return "queued", None, None
        _job_running = True
        _job_cancel.clear()
        _job_token += 1
        return "start", _job_token, _queue.pop(0)


def stage_job(job: Job) -> tuple[str, int | None, Job | None]:
    return stage_jobs([job])


def _taken_outputs() -> set[str]:
    with _job_lock:
        names = {job.instagram.name for job in _queue}
        if _active_output:
            names.add(_active_output)
        return names


def _set_active_output(name: str | None) -> None:
    global _active_output
    with _job_lock:
        _active_output = name


def output_paths(stem: str, count: int, taken: set[str]) -> list[Path]:
    """Nombres distintos para que varias copias no se pisen."""
    folder = project_root() / "output"
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    number = 1
    tried_plain = False
    while len(paths) < count:
        if count == 1 and not tried_plain:
            tried_plain = True
            name = f"{stem}.mp4"
        else:
            name = f"{stem}-{number}.mp4"
            number += 1
        if name in taken or (folder / name).exists():
            continue
        taken.add(name)
        paths.append(folder / name)
    return paths


def owns(token: int) -> bool:
    with _job_lock:
        return _job_token == token


def claim_next(token: int) -> Job | None:
    global _job_running, _job_process
    with _job_lock:
        if _job_token != token or _job_cancel.is_set() or not _queue:
            if _job_token == token:
                _job_running = False
                _job_process = None
            return None
        return _queue.pop(0)


def release_job(token: int) -> None:
    global _job_running, _job_process
    with _job_lock:
        if _job_token != token:
            return
        _job_running = False
        _job_process = None


def stop_if_owner(token: int) -> None:
    with _job_lock:
        if _job_token != token:
            return
        process = _job_process
    if process is not None and process.poll() is None:
        process.kill()
    release_job(token)


def job_cancelled() -> bool:
    return _job_cancel.is_set()


def note_process(process: subprocess.Popen[bytes]) -> None:
    global _job_process
    with _job_lock:
        _job_process = process
        should_kill = _job_cancel.is_set()
    if should_kill and process.poll() is None:
        process.kill()


class _ProcessBox(dict):
    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        if key == "process" and isinstance(value, subprocess.Popen):
            note_process(value)


def cancel_generation() -> str:
    global _job_process
    with _job_lock:
        process = _job_process
        running = _job_running
        _job_cancel.set()
    if not running:
        return "No hay una generación en curso."
    if process is not None and process.poll() is None:
        process.kill()
    _publish(
        "Cancelando…",
        progress_markup(_live_fraction, "Cancelando"),
        busy=True,
        fraction=_live_fraction,
        label="Cancelando",
        keep_video=True,
    )
    return "Cancelando…"


def _buttons(*, busy: bool):
    return gr.update(interactive=not busy), gr.update(interactive=busy)


def _view(status: str, video, bar: str, *, busy: bool):
    generar, cancelar = _buttons(busy=busy)
    return status, video, bar, generar, cancelar


def _screen(status: str, video, bar: str, *, busy: bool, queue_text: str | None = None):
    return (*_view(status, video, bar, busy=busy), queue_text if queue_text is not None else describe_queue())


def _publish(
    status: str,
    bar: str,
    *,
    busy: bool,
    video: str | None = None,
    fraction: float = 0.0,
    label: str = "En espera",
    keep_video: bool = False,
) -> None:
    global _live_status, _live_video, _live_bar, _live_busy, _live_fraction, _live_label
    with _job_lock:
        _live_status = status
        _live_bar = bar
        _live_busy = busy
        _live_fraction = fraction
        _live_label = label
        if not keep_video:
            _live_video = video


def _read_live() -> tuple[str, str | None, str, bool, float, str, str]:
    with _job_lock:
        return (
            _live_status,
            _live_video,
            _live_bar,
            _live_busy,
            _live_fraction,
            _live_label,
            _describe_queue(),
        )


def _mark_started() -> None:
    global _job_started
    _job_started = datetime.now().strftime("%H:%M")


def _with_start(text: str) -> str:
    if not _job_started:
        return text
    if text.endswith("."):
        text = text[:-1]
    return f"{text}. Empezó a las {_job_started}."


def waiting_message(job: Job) -> str:
    if not models_ready():
        return (
            "Descargando el modelo, unos 38 GB, y después generando el video. "
            "Puede tardar más de una hora. No cierres esta ventana."
        )
    if job.seconds >= 8:
        pace = "Un clip largo puede tardar media hora o más."
    elif job.height >= 1900:
        pace = "En 1080p tarda bastante más que en 720p."
    else:
        pace = "En 720p, 2 segundos tardan unos 6 minutos."
    sound = "Sin audio." if not job.audio else "Con audio."
    return f"Generando {job.image.name}. {pace} {sound} No cierres esta ventana."


def _run_one(job: Job) -> str:
    _set_active_output(job.instagram.name)
    try:
        return _run_one_body(job)
    finally:
        _set_active_output(None)


def _begin_tracker() -> GenerationProgress:
    global _tracker
    _tracker = GenerationProgress()
    return _tracker


def _run_one_body(job: Job) -> str:
    tracker = _begin_tracker()
    _mark_started()
    _publish(
        _with_start(waiting_message(job)),
        progress_markup(0.01, "Preparando"),
        busy=True,
        fraction=0.01,
        label="Preparando",
        keep_video=True,
    )
    holder = _ProcessBox()

    def on_output(line: str) -> None:
        if not tracker.feed(line):
            return
        fraction, label = tracker.display()
        percent = round(fraction * 100)
        _publish(
            _with_start(f"{percent}% · {label}. No cierres esta ventana."),
            progress_markup(fraction, label),
            busy=True,
            fraction=fraction,
            label=label,
            keep_video=True,
        )

    try:
        if job_cancelled():
            return "cancelled"
        run_job(job, on_output=on_output, process_holder=holder)
    except (Exception, SystemExit) as exc:
        if job_cancelled():
            return "cancelled"
        message = str(exc).strip() or "la generación se detuvo"
        _publish(
            f"No se pudo generar el video. {message}",
            progress_markup(tracker.fraction, "Se detuvo"),
            busy=True,
            fraction=tracker.fraction,
            label="Se detuvo",
            keep_video=True,
        )
        return "error"
    if job_cancelled():
        return "cancelled"
    _publish(
        f"Listo. El video está en {job.instagram}",
        progress_markup(1, "Listo"),
        busy=True,
        video=str(job.instagram),
        fraction=1,
        label="Listo",
    )
    return "done"


def _worker(token: int, first: Job) -> None:
    job: Job | None = first
    try:
        while job is not None:
            outcome = _run_one(job)
            if outcome == "cancelled" or job_cancelled():
                _publish("Cancelado.", progress_markup(_live_fraction, "Cancelado"), busy=False, keep_video=True)
                release_job(token)
                return
            if queue_waiting():
                _publish(
                    f"{_live_status} Sigue el siguiente de la cola.",
                    _live_bar,
                    busy=True,
                    fraction=_live_fraction,
                    label=_live_label,
                    keep_video=True,
                )
            job = claim_next(token)
            if not owns(token):
                return
        if owns(token):
            _publish(_live_status, _live_bar, busy=False, fraction=_live_fraction, label=_live_label, keep_video=True)
    finally:
        stop_if_owner(token)


def _launch_staged(mode: str, token: int | None, first: Job | None) -> str:
    if mode == "start" and token is not None and first is not None:
        _mark_started()
        _publish(_with_start(waiting_message(first)), progress_markup(0.01, "Preparando"), busy=True, fraction=0.01, label="Preparando", keep_video=True)
        threading.Thread(target=_worker, args=(token, first), daemon=True).start()
        return "started"
    return "queued"


def generate_clip(
    image: str | None,
    prompt: str,
    end: str | None,
    motion: str,
    seconds: float,
    preset: str,
    audio: bool | str,
    copies: float = 1,
    progress: gr.Progress = gr.Progress(),
):
    audio_on = wants_audio(audio)
    idle = progress_markup(0, "En espera")
    start = _as_path(image)
    if start is None:
        yield _screen("Elige una imagen para empezar.", None, idle, busy=False)
        return
    if not prompt or not prompt.strip():
        yield _screen("Escribe qué debe ocurrir en el video.", None, idle, busy=False)
        return

    yield _screen("Revisando la imagen…", None, idle, busy=True)
    try:
        jobs = plan_copies(
            image,
            prompt,
            end,
            motion,
            seconds,
            preset,
            audio_on,
            copies,
        )
    except ValueError as exc:
        yield _screen(str(exc), None, idle, busy=False)
        return

    mode, token, first = stage_jobs(jobs)
    if _launch_staged(mode, token, first) == "queued":
        yield _screen(
            f"En cola: {len(jobs)} videos de {jobs[0].image.name}. Empiezan cuando termine el actual.",
            gr.skip(),
            gr.skip(),
            busy=True,
        )
        return
    try:
        progress(0.01, desc="1% · Preparando")
    except Exception:
        pass
    status = _live_status
    if len(jobs) > 1:
        status = f"{status} Quedan {len(jobs) - 1} en la cola."
    yield _screen(status, _live_video, _live_bar, busy=True)


def plan_copies(
    image: str | None,
    prompt: str,
    end: str | None,
    motion: str,
    seconds: float,
    preset: str,
    audio: bool | str,
    copies: float,
) -> list[Job]:
    count = int(copies)
    if not 1 <= count <= MAX_COPIES:
        raise ValueError(f"la cantidad queda entre 1 y {MAX_COPIES} videos")
    start = _as_path(image)
    if start is None:
        raise ValueError("Elige una imagen para la cola.")
    if not prompt or not prompt.strip():
        raise ValueError("Escribe qué debe ocurrir en el video.")
    taken = _taken_outputs()
    jobs = []
    for output in output_paths(start.stem, count, taken):
        jobs.append(
            plan_job(
                image=start,
                prompt=prompt,
                end=_as_path(end),
                motion=motion,
                seconds=float(seconds),
                preset=preset,
                audio=wants_audio(audio),
                output=output,
            )
        )
    return jobs


def add_to_queue(
    image: str | None,
    prompt: str,
    end: str | None,
    motion: str,
    seconds: float,
    preset: str,
    audio: bool | str,
) -> str:
    try:
        jobs = plan_copies(image, prompt, end, motion, seconds, preset, audio, 1)
    except ValueError as exc:
        return f"{exc}\n{describe_queue()}"
    mode, token, first = stage_jobs(jobs)
    if _launch_staged(mode, token, first) == "started":
        return f"No había un video en curso, así que empieza ahora.\n{describe_queue()}"
    return f"En cola: {jobs[0].image.name}. Empieza cuando termine el video actual.\n{describe_queue()}"


def start_queue() -> str:
    global _job_running, _job_token
    with _job_lock:
        if _job_running:
            return f"El video actual sigue. La cola empieza sola cuando termine.\n{_describe_queue()}"
        if not _queue:
            return _describe_queue()
        _job_cancel.clear()
        _job_running = True
        _job_token += 1
        token = _job_token
        first = _queue.pop(0)
    _launch_staged("start", token, first)
    return f"Empieza el siguiente de la cola.\n{describe_queue()}"


def open_output_folder() -> str:
    folder = project_root() / "output"
    folder.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(["open", str(folder)], check=False)
    if completed.returncode != 0:
        return f"No pude abrir la carpeta {folder}"
    return f"Carpeta abierta: {folder}"


def poll(progress: gr.Progress = gr.Progress()):
    global _last_poll
    status, video, bar, busy, fraction, label, queue_text = _read_live()
    if busy and fraction < 1:
        shown, shown_label = _tracker.display()
        shown = max(fraction, shown)
        if shown_label:
            label = shown_label
        status = _with_start(f"{round(shown * 100)}% · {label}. No cierres esta ventana.")
        bar = progress_markup(shown, label)
        try:
            progress(shown, desc=f"{round(shown * 100)}% · {label}")
        except Exception:
            pass
    snap = (status, bar, busy, queue_text, video)
    if snap == _last_poll:
        return (gr.skip(),) * 6
    previous_video = None if _last_poll is None else _last_poll[4]
    _last_poll = snap
    video_out = gr.skip() if video == previous_video else video
    generar, cancelar = _buttons(busy=busy)
    return status, video_out, bar, generar, cancelar, queue_text


def search_updates():
    yield "Buscando actualizaciones…"
    try:
        report = check_updates()
    except (OSError, RuntimeError) as exc:
        yield f"No se pudo consultar Hugging Face. {exc}"
        return
    if not report.outdated:
        yield report.text
        return
    yield report.text + "\nDescargando solo los archivos que cambiaron."
    try:
        download_models()
    except (OSError, RuntimeError, SystemExit) as exc:
        yield f"La descarga se detuvo. {exc}"
        return
    yield "Actualización lista.\n" + report.text


def _clip_controls():
    prompt = gr.Textbox(
        label="Qué ocurre en el video (mejor en inglés)",
        lines=2,
        placeholder=(
            "Her wings flap strongly, the scarf floats in the wind. "
            "She stays in the same pose. Static camera, no zoom, no cuts."
        ),
    )
    with gr.Row():
        motion = gr.Dropdown(choices=sorted(MOTION_TEXT), value="auto", label="Movimiento")
        seconds = gr.Slider(label="Segundos", minimum=2, maximum=10, value=5, step=1)
        preset = gr.Dropdown(choices=sorted(PRESETS), value="720", label="Resolución")
        audio = gr.Radio(["Con audio", "Sin audio"], value="Con audio", label="Audio")
    return prompt, motion, seconds, preset, audio


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="KlingTrix") as demo:
        gr.Markdown(
            "# KlingTrix\n"
            "Elige una imagen, describe el movimiento y pulsa Generar. "
            "Si pides varios, los demás entran solos a la cola. "
            "Cuando termine, el video aparece al lado y queda guardado en `output/`."
        )
        with gr.Row():
            folder = gr.Button("Abrir carpeta de videos", scale=1)
            updates = gr.Button("Buscar actualizaciones", scale=1)
        folder_note = gr.Textbox(label="Carpeta", value="", lines=1, interactive=False)
        with gr.Tabs():
            with gr.Tab("Generar"):
                with gr.Row(elem_classes=["preview-row"]):
                    image = gr.Image(label="Imagen", type="filepath", sources=["upload"], height=PREVIEW_HEIGHT)
                    end = gr.Image(
                        label="Imagen de cierre, opcional",
                        type="filepath",
                        sources=["upload"],
                        height=PREVIEW_HEIGHT,
                    )
                    video = gr.Video(label="Video", interactive=False, height=PREVIEW_HEIGHT)
                prompt, motion, seconds, preset, audio = _clip_controls()
                copies = gr.Slider(label="Cantidad", minimum=1, maximum=MAX_COPIES, value=1, step=1)
                bar = gr.HTML(value=progress_markup(0, "En espera"))
                with gr.Row():
                    button = gr.Button("Generar", variant="primary", scale=3)
                    cancel = gr.Button("Cancelar", variant="stop", scale=1, interactive=False)
                status = gr.Textbox(
                    label="Estado",
                    value="Elige una imagen y pulsa Generar.",
                    lines=1,
                    interactive=False,
                )
            with gr.Tab("Cola"):
                gr.Markdown(
                    "Agrega aquí otra imagen. Entra a la cola y empieza cuando termine lo que esté en Generar."
                )
                with gr.Row(elem_classes=["preview-row"]):
                    queued_image = gr.Image(label="Imagen", type="filepath", sources=["upload"], height=PREVIEW_HEIGHT)
                    queued_end = gr.Image(
                        label="Imagen de cierre, opcional",
                        type="filepath",
                        sources=["upload"],
                        height=PREVIEW_HEIGHT,
                    )
                queued_prompt, queued_motion, queued_seconds, queued_preset, queued_audio = _clip_controls()
                with gr.Row():
                    enqueue = gr.Button("Agregar a la cola", variant="primary", scale=2)
                    resume = gr.Button("Empezar la cola", scale=1)
                queue_box = gr.Textbox(label="En cola", value="La cola está vacía.", lines=6, interactive=False)
        timer = gr.Timer(1)
        folder.click(open_output_folder, outputs=[folder_note])
        updates.click(search_updates, outputs=[status])
        cancel.click(cancel_generation, outputs=[status])
        button.click(
            generate_clip,
            inputs=[image, prompt, end, motion, seconds, preset, audio, copies],
            outputs=[status, video, bar, button, cancel, queue_box],
        )
        enqueue.click(
            add_to_queue,
            inputs=[
                queued_image,
                queued_prompt,
                queued_end,
                queued_motion,
                queued_seconds,
                queued_preset,
                queued_audio,
            ],
            outputs=[queue_box],
        )
        resume.click(start_queue, outputs=[queue_box])
        timer.tick(
            poll,
            outputs=[status, video, bar, button, cancel, queue_box],
            show_progress="hidden",
            concurrency_id="poll",
            concurrency_limit=1,
        )
    return demo


def launch(*, open_browser: bool = True, port: int = 7860) -> None:
    demo = build_demo()
    demo.queue(default_concurrency_limit=8)
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        inbrowser=open_browser,
        show_error=True,
        css=PAGE_CSS,
    )
