"""Comprueba el plano de image-to-video sin cargar el modelo."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from klingtrix.engine import build_generate_command
from klingtrix.job import plan_job
from klingtrix.shot import check_end_area, check_frame, compose_prompt, read_frame
from klingtrix.specs import frames_for_seconds


class PromptTests(unittest.TestCase):
    def test_auto_keeps_the_user_prompt(self) -> None:
        self.assertEqual(compose_prompt("el pelo se mueve", "auto", False), "el pelo se mueve")

    def test_large_motion_and_end_frame_are_written_into_the_prompt(self) -> None:
        text = compose_prompt("camina", "large", True)
        self.assertIn("camina", text)
        self.assertIn("Wide", text)
        self.assertIn("last image", text)

    def test_prompt_over_the_kling_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compose_prompt("a" * 3073, "auto", False)


class FrameTests(unittest.TestCase):
    def test_vertical_frame_is_accepted(self) -> None:
        check_frame(720, 1280, 1000, "inicio")

    def test_short_side_below_300_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_frame(200, 400, 1000, "inicio")

    def test_end_frame_must_be_a_similar_size(self) -> None:
        check_end_area((720, 1280), (700, 1240))
        with self.assertRaises(ValueError):
            check_end_area((720, 1280), (400, 400))

    def test_read_frame_accepts_a_png(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inicio.png"
            Image.new("RGB", (720, 1280), "white").save(path)
            self.assertEqual(read_frame(path, "inicio"), (720, 1280))


class UpdateTests(unittest.TestCase):
    def test_same_commit_is_current(self) -> None:
        from klingtrix.engine import summarize_update

        text, outdated = summarize_update("Video", "abcdef123456", "abcdef123456")
        self.assertFalse(outdated)
        self.assertIn("al día", text)

    def test_different_commit_is_an_update(self) -> None:
        from klingtrix.engine import summarize_update

        text, outdated = summarize_update("Video", "aaaaaaaabbbb", "cccccccddddd")
        self.assertTrue(outdated)
        self.assertIn("versión nueva", text)

    def test_ten_seconds_lands_on_the_model_grid(self) -> None:
        self.assertEqual(frames_for_seconds(10), 241)

    def test_silent_choice_is_recognized(self) -> None:
        from klingtrix.ui import wants_audio

        self.assertFalse(wants_audio("Sin audio"))
        self.assertTrue(wants_audio("Con audio"))

    def test_silent_export_drops_the_audio_track(self) -> None:
        from klingtrix.export import export_command

        silent = export_command(Path("in.mp4"), Path("out.mp4"), audio=False)
        audible = export_command(Path("in.mp4"), Path("out.mp4"), audio=True)
        self.assertIn("-an", silent)
        self.assertNotIn("-an", audible)
        self.assertIn("0:a?", audible)

    def test_progress_reaches_the_end_of_both_passes(self) -> None:
        from klingtrix.progress import GenerationProgress

        tracker = GenerationProgress()
        lines = [
            "[Loading text encoder (Gemma)] ...",
            "[Loading text encoder (Gemma)] done in 8.0s",
            "[Encoding prompt] ...",
            "[Encoding prompt] done in 2.0s",
            "[Loading transformer (transformer-distilled-1.1.safetensors)] ...",
            "[estimate] denoising: 8 steps x 1 passes over 1540 video + 51 audio tokens = 8 forwards",
            "Denoising:  12%|█▎        | 1/8 [00:20<02:20, 20.00s/it]",
            "Denoising: 100%|██████████| 8/8 [02:40<00:00, 20.00s/it]",
            "[estimate] denoising: 3 steps x 1 passes over 6160 video + 51 audio tokens = 3 forwards",
            "Denoising:  33%|███▎      | 1/3 [00:40<01:20, 40.00s/it]",
            "Denoising: 100%|██████████| 3/3 [02:00<00:00, 40.00s/it]",
            "[Loading decoders (VAE + audio + vocoder)] ...",
            "[Decoding video + audio + muxing] ...",
            "[Decoding video + audio + muxing] done in 30.0s",
            "[klingtrix] exporting",
        ]
        for line in lines:
            tracker.feed(line)
        self.assertGreaterEqual(tracker.fraction, 0.99)
        self.assertEqual(tracker.label, "Ajustando el formato")

        step = GenerationProgress()
        step.feed("Denoising:  38%|███▊      | 3/8 [00:10<?, ?it/s]")
        self.assertEqual(step.label, "Primera pasada, 3 de 8")


class JobTests(unittest.TestCase):
    def test_plan_saves_the_instagram_file_beside_the_native_clip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retrato.png"
            Image.new("RGB", (720, 1280), "white").save(path)
            job = plan_job(image=path, prompt="se mueve el pelo", seconds=5, preset="720")
        self.assertEqual(job.instagram.name, "retrato.mp4")
        self.assertEqual(job.native.name, "retrato.native.mp4")
        self.assertEqual(job.frames, 121)

    def test_interface_asks_for_an_image_before_generating(self) -> None:
        from klingtrix.ui import generate_clip

        status, video, bar, generar, cancelar, *_rest = next(generate_clip(None, "hola", None, "auto", 5, "720", True))
        self.assertIn("Elige una imagen", status)
        self.assertIsNone(video)
        self.assertIn("0%", bar)
        self.assertTrue(generar["interactive"])
        self.assertFalse(cancelar["interactive"])

    def test_a_running_job_rejects_a_second_one_and_can_be_cancelled(self) -> None:
        from klingtrix import ui

        ui.finish_job()
        self.assertTrue(ui.begin_job())
        self.assertFalse(ui.begin_job())
        self.assertEqual(ui.cancel_generation(), "Cancelando…")
        ui.finish_job()
        self.assertEqual(ui.cancel_generation(), "No hay una generación en curso.")

    def test_a_queued_clip_waits_until_the_current_one_finishes(self) -> None:
        from klingtrix import ui

        ui.finish_job()
        ui.clear_queue()
        self.assertIsNotNone(ui.begin_job())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "siguiente.png"
            Image.new("RGB", (720, 1280), "white").save(path)
            job = plan_job(image=path, prompt="the hair moves", seconds=5, preset="720")
            mode, _token, first = ui.stage_job(job)
        self.assertEqual(mode, "queued")
        self.assertIsNone(first)
        self.assertIn("siguiente.mp4", ui.describe_queue())
        ui.finish_job()
        ui.clear_queue()

    def test_several_copies_of_one_prompt_get_distinct_files(self) -> None:
        from klingtrix import ui

        ui.finish_job()
        ui.clear_queue()
        self.assertIsNotNone(ui.begin_job())
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "copias-lote.png"
                Image.new("RGB", (720, 1280), "white").save(path)
                jobs = ui.plan_copies(str(path), "the hair moves", None, "auto", 5, "720", True, 3)
                mode, _token, first = ui.stage_jobs(jobs)
            names = [job.instagram.name for job in jobs]
            self.assertEqual(names, ["copias-lote-1.mp4", "copias-lote-2.mp4", "copias-lote-3.mp4"])
            self.assertEqual(mode, "queued")
            self.assertIsNone(first)
            listed = ui.describe_queue()
            self.assertIn("copias-lote-1.mp4", listed)
            self.assertIn("copias-lote-3.mp4", listed)
        finally:
            ui.finish_job()
            ui.clear_queue()

    def test_open_output_folder_asks_finder(self) -> None:
        from unittest.mock import patch

        from klingtrix.ui import open_output_folder

        with patch("klingtrix.ui.subprocess.run") as run:
            run.return_value.returncode = 0
            message = open_output_folder()
        command = run.call_args.args[0]
        self.assertEqual(command[0], "open")
        self.assertTrue(str(command[1]).endswith("output"))
        self.assertIn("Carpeta abierta", message)

    def test_interface_reports_an_image_that_is_too_small(self) -> None:
        from klingtrix.ui import generate_clip

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chica.png"
            Image.new("RGB", (120, 200), "white").save(path)
            messages = list(generate_clip(str(path), "se mueve", None, "auto", 5, "720", True))
        self.assertIn("300", messages[-1][0])
        self.assertIsNone(messages[-1][1])


class CommandTests(unittest.TestCase):
    def test_five_seconds_lands_on_the_model_grid(self) -> None:
        self.assertEqual(frames_for_seconds(5), 121)

    def test_end_image_and_silent_export_reach_the_engine(self) -> None:
        command = build_generate_command(
            engine=Path("/tmp/engine"),
            image=Path("/tmp/inicio.png"),
            end_image=Path("/tmp/cierre.png"),
            prompt="camina hacia la cámara",
            width=704,
            height=1280,
            frames=121,
            output=Path("/tmp/out.mp4"),
            seed=7,
            low_ram=False,
            audio=False,
        )
        self.assertEqual(command[command.index("--image") + 1 : command.index("--image") + 4], ["/tmp/inicio.png", "0", "1.0"])
        end = command.index("last")
        self.assertEqual(command[end - 1 : end + 2], ["/tmp/cierre.png", "last", "1.0"])
        self.assertIn("--no-audio", command)
        self.assertIn("121", command)
        self.assertEqual(command[command.index("--seed") + 1], "7")


if __name__ == "__main__":
    unittest.main()
