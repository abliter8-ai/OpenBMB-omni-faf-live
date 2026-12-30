class FafPcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunk = 1600; // 100 ms @ 16 kHz
    this._outBuf = new Int16Array(this._chunk);
    this._outPos = 0;
    this._phase = 0;
    this._rmsSum = 0;
    this._rmsCount = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch || !ch.length) return true;

    const ratio = sampleRate / 16000;
    const len = ch.length;
    for (let i = 0; i < len; i++) {
      this._rmsSum += ch[i] * ch[i];
    }
    this._rmsCount += len;

    // Anti-aliased box-filtered fractional downsampler to exact 16 kHz
    let pos = this._phase;
    while (pos < len) {
      const start = Math.floor(pos);
      const end = Math.min(len, Math.max(start + 1, Math.floor(pos + ratio)));
      let acc = 0;
      for (let j = start; j < end; j++) acc += ch[j];
      const s = Math.max(-1, Math.min(1, acc / (end - start)));
      this._outBuf[this._outPos++] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
      pos += ratio;

      if (this._outPos >= this._chunk) {
        const rms = Math.sqrt(this._rmsSum / Math.max(1, this._rmsCount));
        this._rmsSum = 0;
        this._rmsCount = 0;
        const payload = this._outBuf;
        this._outBuf = new Int16Array(this._chunk);
        this._outPos = 0;
        this.port.postMessage({ pcm: payload.buffer, rms }, [payload.buffer]);
      }
    }
    this._phase = pos - len;
    return true;
  }
}

registerProcessor("faf-pcm-capture", FafPcmCaptureProcessor);
