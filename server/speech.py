"""In-memory audio encoding for the synthetic test suite."""

import io
import wave


def wav(pcm, rate):
    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", ""))
        output.writeframes(pcm)
    return data.getvalue()
