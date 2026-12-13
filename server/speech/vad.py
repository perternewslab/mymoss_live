"""Silero voice activity detection (v5/v6 ONNX export) on the CPU.

One ONNX session is shared by every connection. Each connection owns its own
recurrent state, so no audio context ever crosses sessions.
"""

from functools import cache

from ..config import MODELS

FILE = MODELS / "silero_vad.onnx"
SAMPLES = 512  # 32 ms at 16 kHz
BYTES = SAMPLES * 2
URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"


def configured():
    return FILE.is_file()


@cache
def _session():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(FILE), sess_options=options, providers=["CPUExecutionProvider"])


class Vad:
    """Streaming speech probability for consecutive 32 ms frames of 16 kHz PCM16."""

    def __init__(self):
        import numpy as np

        self.np = np
        self.session = _session()
        self.rate = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self):
        np = self.np
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros((1, 64), np.float32)

    def __call__(self, frame: bytes) -> float:
        np = self.np
        if len(frame) != BYTES:
            raise ValueError("VAD needs 512 samples of mono 16 kHz PCM16")
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32).reshape(1, SAMPLES) / 32768.0
        window = np.concatenate([self.context, samples], axis=1)
        prob, self.state = self.session.run(None, {"input": window, "state": self.state, "sr": self.rate})
        self.context = window[:, -64:]
        return float(prob[0, 0])


def warmup():
    Vad()(bytes(BYTES))
