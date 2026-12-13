class ReadingFrames extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = 0;
    this.used = 0;
    this.packet = new ArrayBuffer(4096);
    this.view = new DataView(this.packet);
    this.finished = false;
    this.port.onmessage = () => this.finish();
  }

  flush() {
    const pcm = this.packet.slice(0, this.used * 2);
    this.port.postMessage(pcm, [pcm]);
    this.used = 0;
  }

  finish(limit = false) {
    if (this.finished) return;
    this.finished = true;
    if (this.used) this.flush();
    this.port.postMessage({finished: true, limit});
  }

  process(inputs) {
    if (this.finished) return false;
    const audio = inputs[0]?.[0];
    if (!audio) return true;
    for (const sample of audio) {
      this.view.setInt16(2 * this.used++, Math.max(-32768, Math.min(32767, Math.round(sample * 32768))), true);
      if (this.used === this.packet.byteLength / 2) this.flush();
      if (++this.samples >= 24 * sampleRate) {
        this.finish(true);
        return false;
      }
    }
    return true;
  }
}

registerProcessor("reading-frames", ReadingFrames);
