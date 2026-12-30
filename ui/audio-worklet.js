class FafPcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._acc = [];
    this._accLen = 0;
    this._chunk = 1600; // ~100 ms @ 16 kHz
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch || !ch.length) return true;
    // Downsample from AudioContext sampleRate to 16 kHz PCM16
    const ratio = sampleRate / 16000;
    let sq = 0;
    for (let i = 0; i < ch.length; i++) sq += ch[i] * ch[i];
    const rms = Math.sqrt(sq / ch.length);

    const outLen = Math.max(1, Math.floor(ch.length / ratio));
    const out = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = Math.min(ch.length - 1, Math.floor(i * ratio));
      const s = Math.max(-1, Math.min(1, ch[idx]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    this._acc.push(out);
    this._accLen += out.length;
    if (this._accLen >= this._chunk) {
      const merged = new Int16Array(this._accLen);
      let off = 0;
      for (const part of this._acc) {
        merged.set(part, off);
        off += part.length;
      }
      this._acc = [];
      this._accLen = 0;
      this.port.postMessage({ pcm: merged.buffer, rms }, [merged.buffer]);
    }
    return true;
  }
}

registerProcessor("faf-pcm-capture", FafPcmCaptureProcessor);
