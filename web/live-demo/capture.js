// Integrate the incoming mono signal over each 16 kHz sample window. Keep
// the fractional remainder across render blocks (including 44.1 kHz devices).
class LiveCapture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.phase = 0
    this.total = 0
    this.frame = new DataView(new ArrayBuffer(640)) // 20 ms of S16LE
    this.offset = 0
  }

  process(inputs, outputs) {
    const mono = inputs[0]?.[0]
    for (let i = 0; i < outputs[0][0].length; i++) {
      const sample = mono?.[i] ?? 0
      let left = 16000
      while (left) {
        const weight = Math.min(sampleRate - this.phase, left)
        left -= weight
        this.total += sample * weight
        this.phase += weight
        if (this.phase !== sampleRate) continue
        const pcm = Math.round(this.total / sampleRate * 32768)
        this.frame.setInt16(this.offset, Math.min(32767, Math.max(-32768, pcm)), true)
        this.phase = this.total = 0
        this.offset += 2
        if (this.offset === this.frame.byteLength) {
          this.port.postMessage(this.frame.buffer, [this.frame.buffer])
          this.frame = new DataView(new ArrayBuffer(640))
          this.offset = 0
        }
      }
    }
    // No microphone loopback. Send silence and speech alike throughout playback.
    return true
  }
}

registerProcessor('live-capture', LiveCapture)
