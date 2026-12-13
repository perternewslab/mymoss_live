"""Speech tests use generated voices only. The ordinary suite never fetches a model."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from server import local_audio as audio
from tools import setup_audio


class LocalAudioCase(unittest.TestCase):
    def test_configured_needs_every_asset_and_dependency(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audio, "BASE", Path(tmp)):
            self.assertFalse(audio.configured())
            for model, names in audio.FILES.items():
                (Path(tmp) / model).mkdir()
                for name in names:
                    (Path(tmp) / model / name).touch()
            with patch.object(audio, "find_spec", return_value=True):
                self.assertFalse(audio.configured())
                (Path(tmp) / audio.VAD).touch()
                self.assertTrue(audio.configured())
            with patch.object(audio, "find_spec", return_value=None):
                self.assertFalse(audio.configured())

    def test_rejected_download_leaves_existing_model_untouched(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audio, "BASE", Path(tmp)):
            path = Path(tmp) / audio.VAD
            path.write_bytes(b"previous version")
            with patch.object(httpx, "stream") as request:
                request.return_value.__enter__.return_value = httpx.Response(
                    200, content=b"corrupted", request=httpx.Request("GET", "https://example.invalid")
                )
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    setup_audio.install(audio.VAD)
            self.assertEqual(path.read_bytes(), b"previous version")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_valid_download_is_installed(self):
        payload = b"synthetic model"
        assets = {audio.VAD: ("asr-models", hashlib.sha256(payload).hexdigest())}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(audio, "BASE", Path(tmp)),
            patch.dict(setup_audio.ASSETS, assets),
            patch.object(httpx, "stream") as request,
        ):
            request.return_value.__enter__.return_value = httpx.Response(
                200, content=payload, request=httpx.Request("GET", "https://example.invalid")
            )
            setup_audio.install(audio.VAD)
            self.assertEqual((Path(tmp) / audio.VAD).read_bytes(), payload)

    def test_maths_operators_are_spoken(self):
        self.assertEqual(audio._spoken("a²+b^2=c²"), "a的平方加b的平方等于c的平方")
        self.assertEqual(audio._spoken("算一算5-2＝3"), "算一算5减2等于3")
        self.assertEqual(audio._spoken("What is 3×4?"), "What is 3 times 4?")
        self.assertNotIn("平方", audio._spoken("2^20"))
        self.assertEqual(audio._spoken("👋。"), "")


@unittest.skipUnless(audio.configured(), "optional local speech models not installed")
class LocalModelCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audio.warmup()

    def test_speech_round_trip_and_isolated_detector_state(self):
        import numpy as np
        import soxr

        pcm = audio.synthesize("你好，今天我们一起学习。")
        samples = np.frombuffer(pcm, dtype="<i2")
        self.assertGreater(len(samples), 48000)
        self.assertGreater(np.abs(samples).max(), 1000)
        self.assertLess(np.abs(samples).max(), 32000)
        speech = soxr.resample(samples, 48000, 16000).tobytes()
        a, b = audio.create_vad(), audio.create_vad()
        detected, silence = [], []
        for offset in range(0, len(speech) - 1023, 1024):
            detected.append(a(speech[offset : offset + 1024]))
            silence.append(b(bytes(1024)))
        self.assertGreater(max(detected), 0.8)
        self.assertLess(max(silence), 0.35)
        self.assertIn("学习", audio.transcribe(speech))

    def test_silent_or_malformed_frames(self):
        self.assertEqual(audio.transcribe(bytes(16000)), "")
        self.assertEqual(audio.synthesize(""), b"")
        with self.assertRaises(ValueError):
            audio.create_vad()(bytes(1022))
        with self.assertRaises(ValueError):
            audio.transcribe(bytes(2049))
        with self.assertRaises(ValueError):
            audio.synthesize("大" * 300)
