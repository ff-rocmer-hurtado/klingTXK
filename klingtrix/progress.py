"""Convierte las líneas del motor en un avance de 0 a 1.

Solo lee texto que el motor ya escribe. No pide pasos extra ni toca la GPU.
"""

from __future__ import annotations

import re
import threading
import time

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_PHASES = (
    ("Loading text encoder", 0.02, 0.06, "Cargando el modelo de texto"),
    ("Encoding prompt", 0.06, 0.10, "Leyendo la descripción"),
    ("Loading transformer", 0.10, 0.18, "Cargando el modelo de video"),
    ("Loading decoders", 0.90, 0.93, "Cargando el decodificador"),
    ("Decoding", 0.93, 0.98, "Decodificando el video"),
)
_DENOISE = re.compile(r"Denoising(?: \([^)]*\))?:.*?(\d+)\s*/\s*(\d+)")
_ESTIMATE = re.compile(r"\[estimate\] denoising: (\d+) steps")
_REMAINING = re.compile(
    r"\[estimate\] denoising: ~(.+?) remaining \(([0-9.]+) s/forward\)"
)
_STAGE_SPANS = ((0.18, 0.55), (0.55, 0.90))
# No llega al final del paso antes de que el motor lo confirme.
_STEP_CREEP = 0.9


def clean_log_line(line: str) -> str:
    return _ANSI.sub("", line).strip()


class GenerationProgress:
    """El porcentaje sube con las dos pasadas del modelo y no retrocede."""

    def __init__(self) -> None:
        self.fraction = 0.0
        self.label = "Preparando"
        self._lock = threading.RLock()
        self._estimates = 0
        self._stage = 0
        self._base_label = "Preparando"
        self._target = 0.0
        self._started: float | None = None
        self._step_seconds = 0.0
        self._last_line = ""
        self._remaining_text = ""

    def feed(self, line: str, *, now: float | None = None) -> bool:
        text = clean_log_line(line)
        if not text:
            return False
        with self._lock:
            return self._feed(text, time.monotonic() if now is None else now)

    def display(self, now: float | None = None) -> tuple[float, str]:
        """Porcentaje visible. Entre dos pasos avanza con el ritmo que el motor ya midió."""
        with self._lock:
            fraction = self.fraction
            if (
                self._step_seconds > 0
                and self._target > fraction
                and self._started is not None
            ):
                clock = time.monotonic() if now is None else now
                elapsed = max(0.0, clock - self._started)
                portion = min(_STEP_CREEP, elapsed / self._step_seconds)
                fraction += (self._target - fraction) * portion
            return fraction, self.label

    def _feed(self, text: str, now: float) -> bool:
        if text == self._last_line:
            return False
        self._last_line = text
        if text == "[klingtrix] exporting":
            self._pause_between_steps()
            return self._set(0.99, "Ajustando el formato")

        phase = self._phase(text)
        if phase is not None:
            start, end, label = phase
            self._pause_between_steps()
            return self._set(end if "done in" in text else start, label)

        if _ESTIMATE.search(text):
            self._estimates += 1
            self._stage = 1 if self._estimates == 1 else 2
            start, _end = _STAGE_SPANS[self._stage - 1]
            name = "Primera pasada" if self._stage == 1 else "Segunda pasada"
            self._pause_between_steps()
            return self._set(start, name)

        remaining = _REMAINING.search(text)
        if remaining is not None:
            seconds = float(remaining.group(2))
            if seconds > 0:
                self._step_seconds = seconds
                self._started = now
            self._remaining_text = remaining.group(1).strip()
            return self._set(self.fraction, self._with_remaining(self._base_label))

        match = _DENOISE.search(text)
        if match is None:
            return False
        done = int(match.group(1))
        total = max(1, int(match.group(2)))
        if self._stage == 0:
            self._stage = 1
        start, end = _STAGE_SPANS[self._stage - 1]
        name = "Primera pasada" if self._stage == 1 else "Segunda pasada"
        fraction = start + (end - start) * (done / total)
        if done < total:
            self._target = start + (end - start) * ((done + 1) / total)
            self._started = now
        else:
            self._target = fraction
            self._pause_between_steps()
        return self._set(fraction, self._with_remaining(f"{name}, {done} de {total}"))

    def _pause_between_steps(self) -> None:
        self._step_seconds = 0.0
        self._remaining_text = ""

    def _with_remaining(self, label: str) -> str:
        if not self._remaining_text:
            return label
        return f"{label} · quedan ~{self._remaining_text}"

    def _phase(self, text: str) -> tuple[float, float, str] | None:
        if not text.startswith("["):
            return None
        for needle, start, end, label in _PHASES:
            if needle in text:
                return start, end, label
        return None

    def _set(self, fraction: float, label: str) -> bool:
        fraction = min(1.0, max(self.fraction, fraction))
        changed = fraction != self.fraction or label != self.label
        self.fraction = fraction
        self.label = label
        self._base_label = label.split(" · quedan", 1)[0]
        return changed
