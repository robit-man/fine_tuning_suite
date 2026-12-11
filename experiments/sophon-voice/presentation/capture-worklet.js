/* Capture continuous microphone input as 20 ms mono PCM16LE packets. */
class VoiceFrames extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new ArrayBuffer(640);
    this.view = new DataView(this.packet);
    this.length = 0;
    this.phase = 0;
    this.sum = 0;
    this.count = 0;
  }

  process(inputs) {
    const wave = inputs[0]?.[0];
    if (!wave) return true;
    for (const sample of wave) {
      this.sum += sample;
      this.count += 1;
      this.phase += 16000;
      if (this.phase < sampleRate) continue;
      this.phase -= sampleRate;
      const pcm = Math.max(-32768, Math.min(32767, Math.round(32768 * this.sum / this.count)));
      this.view.setInt16(this.length * 2, pcm, true);
      this.sum = 0;
      this.count = 0;
      if (++this.length === 320) {
        this.port.postMessage(this.packet, [this.packet]);
        this.packet = new ArrayBuffer(640);
        this.view = new DataView(this.packet);
        this.length = 0;
      }
    }
    return true;
  }
}

registerProcessor("voice-frames", VoiceFrames);
