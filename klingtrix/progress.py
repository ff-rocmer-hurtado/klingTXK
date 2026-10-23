"""Convierte las líneas del motor en un avance de 0 a 1."""

from __future__ import annotations

import re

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
_STAGE_SPANS = ((0.18, 0.55), (0.55, 0.90))


def clean_log_line(line: str) -> str:
    return _ANSI.sub("", line).strip()


class GenerationProgress:
    """El porcentaje sube con las dos pasadas del modelo y no retrocede."""

    def __init__(self) -> None:
        self.fraction = 0.0
        self.label = "Preparando"
        self._estimates = 0
        self._stage = 0

    def feed(self, line: str) -> bool:
        text = clean_log_line(line)
        if not text:
            return False
        if text == "[klingtrix] exporting":
            return self._set(0.99, "Ajustando el formato")

        phase = self._phase(text)
        if phase is not None:
            start, end, label = phase
            return self._set(end if "done in" in text else start, label)

        if _ESTIMATE.search(text):
            self._estimates += 1
            self._stage = 1 if self._estimates == 1 else 2
            start, _end = _STAGE_SPANS[self._stage - 1]
            name = "Primera pasada" if self._stage == 1 else "Segunda pasada"
            return self._set(start, name)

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
        return self._set(fraction, f"{name}, {done} de {total}")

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
        return changed
