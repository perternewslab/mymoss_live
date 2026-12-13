"""Change speaking rate without changing pitch (waveform-similarity overlap-add).

Streaming: feed arbitrary chunks of float32 mono audio, get the time-scaled
audio back with a latency of about one frame. speed > 1 is faster.
"""

import numpy as np


class Stretch:
    def __init__(self, speed, rate=48000):
        self.speed = float(speed)
        self.frame = rate // 20  # 50 ms analysis frames
        self.hop = self.frame // 2  # 25 ms synthesis hop
        self.step = self.hop * self.speed  # analysis hop
        self.search = rate // 100  # +/- 10 ms alignment search
        self.window = np.hanning(self.frame + 1)[: self.frame].astype(np.float32)
        self.buffer = np.zeros(0, np.float32)
        self.offset = 0  # absolute index of buffer[0]
        self.position = 0.0  # absolute nominal start of the next frame
        self.tail = None  # second half of the previous windowed frame
        self.follow = 0  # absolute index where the previous frame would naturally continue
        self.received = 0  # real input samples so far

    def feed(self, audio, last=False):
        if self.speed == 1.0:
            return audio
        self.buffer = np.concatenate([self.buffer, audio.astype(np.float32)])
        self.received += len(audio)
        out = []
        while True:
            nominal = int(self.position)
            need = nominal + self.search + self.frame
            end = self.offset + len(self.buffer)
            if need > end:
                if not last or nominal + self.hop >= self.received:
                    break  # wait for more input, or all real input has been used
                self.buffer = np.concatenate([self.buffer, np.zeros(need - end, np.float32)])  # pad the final frames
            start = nominal
            if self.tail is not None:
                # Pick the nearby position that best continues the audio already written.
                low = max(self.offset, nominal - self.search)
                high = nominal + self.search
                region = self.buffer[low - self.offset : high - self.offset + self.hop]
                reference = self.buffer[self.follow - self.offset : self.follow - self.offset + self.hop]
                if len(reference) == self.hop and len(region) >= self.hop:
                    start = low + int(np.argmax(np.correlate(region, reference, mode="valid")))
            frame = self.buffer[start - self.offset : start - self.offset + self.frame] * self.window
            if self.tail is None:
                out.append(frame[: self.hop] / np.maximum(self.window[: self.hop], 0.2))  # undo the fade-in once
            else:
                out.append(self.tail + frame[: self.hop])
            self.tail = frame[self.hop :]
            self.follow = start + self.hop
            self.position += self.step
            drop = min(int(self.position) - self.search, self.follow) - self.offset
            if drop > 0:
                self.buffer = self.buffer[drop:]
                self.offset += drop
        if last and self.tail is not None:
            out.append(self.tail)
            self.tail = None
        return np.concatenate(out) if out else audio[:0]
