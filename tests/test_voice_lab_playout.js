"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const lab = fs.readFileSync(path.join(__dirname, "../experiments/sophon-voice/presentation/lab.js"), "utf8");

function browser(globals = {}) {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) {
      elements.set(id, {addEventListener() {}, prepend() {}, replaceChildren(...options) {
        this.options = options;
        this.value = options[0]?.value;
      }, children: [], textContent: ""});
    }
    return elements.get(id);
  }
  const buffers = [];
  const clock = {
    currentTime: 0,
    createBuffer: (_, samples, rate) => ({
      duration: samples / rate,
      getChannelData: () => new Float32Array(samples)
    }),
    createBufferSource() {
      const source = {
        connect() {},
        start(time) { this.startAt = time; },
        stop() { this.stopped = true; }
      };
      buffers.push(source);
      return source;
    }
  };
  const scope = vm.createContext({
    document: {getElementById: element, createElement: () => ({})},
    performance: {now: () => clock.currentTime * 1000}, clock,
    fetch: () => new Promise(() => {}), WebSocket: {OPEN: 1}, ...globals
  });
  vm.runInContext(lab, scope);
  vm.runInContext("audio = clock", scope);
  const run = script => vm.runInContext(script, scope);
  const message = body => run("conversationMessage({data: " + JSON.stringify(JSON.stringify(body)) + "})");
  return {run, clock, buffers, message, element};
}

test("low buffered lead preserves PCM continuity until a real underrun", () => {
  const {run, clock, buffers} = browser();
  run('newOutput("direct", element("speech-status"), "Generation complete.")');
  run("play(new Uint8Array(1920))");
  clock.currentTime = .060;
  run("play(new Uint8Array(1920))");
  clock.currentTime = .105;
  run("play(new Uint8Array(1920))");
  assert.deepEqual(buffers.map(source => Math.round(source.startAt * 1000)), [35, 75, 115]);
  assert.equal(run('logs.filter(row => row.type === "playback.underrun").length'), 0);

  clock.currentTime = .170;
  run("play(new Uint8Array(1920))");
  assert.equal(Math.round(buffers.at(-1).startAt * 1000), 205);
  assert.equal(run('logs.find(row => row.type === "playback.underrun").gap_ms'), 50);
});

test("stream completion waits for every scheduled buffer to drain", () => {
  const {run, clock, buffers, message, element} = browser();
  message({type: "input.committed", generation: 1, queued: 0});
  run("play(new Uint8Array(1920)); play(new Uint8Array(1920))");
  message({type: "response.done", generation: 1});
  assert.equal(element("conversation-status").textContent, "Playing…");
  buffers[0].onended();
  assert.equal(run('logs.filter(row => row.type === "playback.drained").length'), 0);
  clock.currentTime = .115;
  buffers[1].onended();
  assert.equal(element("conversation-status").textContent, "Reply complete.");
  assert.equal(run('logs.find(row => row.type === "playback.drained").scheduled_samples'), 1920);
});

test("speech onset stops scheduled conversation buffers after model completion", () => {
  const {run, buffers, message} = browser();
  message({type: "input.committed", generation: 1, queued: 0});
  run("play(new Uint8Array(1920)); play(new Uint8Array(1920))");
  message({type: "response.done", generation: 1});
  message({type: "input.speech_started"});
  assert.equal(buffers.every(buffer => buffer.stopped), true);
  assert.equal(run('logs.filter(row => row.type === "playback.cancelled").length'), 1);
});

test("late cancellation cannot stop direct playback or count a stopped reply as drained", () => {
  const {run, buffers, message, element} = browser();
  message({type: "input.committed", generation: 1, queued: 0});
  run("play(new Uint8Array(1920))");
  message({type: "response.done", generation: 1});
  run('silence(); newOutput("direct", element("speech-status"), "Generation complete."); play(new Uint8Array(1920))');
  message({type: "response.cancel", generation: 1});
  message({type: "response.text", generation: 1, text: "Discarded reply"});
  buffers[0].onended();
  assert.equal(buffers[0].stopped, true);
  assert.equal(buffers[1].stopped, undefined);
  assert.equal(element("result").textContent, "");
  assert.equal(run('logs.filter(row => row.type === "playback.drained").length'), 0);
  run("finishOutput(currentOutput)");
  buffers[1].onended();
  assert.equal(element("speech-status").textContent, "Generation complete.");
  assert.equal(run('logs.find(row => row.type === "playback.drained").source'), "direct");
});

test("a failed streamed turn discards its queued audio and retains the error", () => {
  const {run, buffers, message, element} = browser();
  message({type: "input.committed", generation: 1, queued: 0});
  run("play(new Uint8Array(1920))");
  message({type: "response.error", generation: 1, reason: "Model disconnected"});
  buffers[0].onended();
  assert.equal(buffers[0].stopped, true);
  assert.equal(element("conversation-status").textContent, "Model disconnected");
  assert.equal(run('logs.filter(row => row.type === "playback.drained").length'), 0);
});

test("the lab distinguishes model wait from visible generation and ignores stale text", () => {
  const {message, element} = browser();
  message({type: "input.committed", generation: 2, queued: 0});
  assert.equal(element("conversation-status").textContent, "Processing turn…");
  message({type: "input.text", generation: 2, text: "Current request"});
  assert.equal(element("conversation-status").textContent, "Waiting for the model…");
  message({type: "response.delta", generation: 1, text: "Prior reply"});
  message({type: "response.delta", generation: 2, text: " "});
  assert.equal(element("conversation-status").textContent, "Waiting for the model…");
  message({type: "response.delta", generation: 2, text: "Current reply"});
  assert.equal(element("conversation-status").textContent, "Generating reply…");
  assert.equal(element("result").textContent.trim(), "Current reply");
});

test("microphone selection opens the exact device and records settings without its identifier", async () => {
  const track = {stop() { this.stopped = true; }, addEventListener() {}, getSettings() {
    return {sampleRate: 48000, channelCount: 1, echoCancellation: true, deviceId: "usb-private"};
  }};
  const stream = {getTracks: () => [track], getAudioTracks: () => [track]};
  let request;
  const {run, clock, element} = browser({
    navigator: {mediaDevices: {
      async enumerateDevices() {
        return [{kind: "audioinput", deviceId: "default"},
          {kind: "audioinput", deviceId: "usb-private", label: "USB mic"},
          {kind: "audiooutput", deviceId: "speaker", label: "Speaker"}];
      },
      async getUserMedia(constraints) { request = constraints; return stream; }
    }},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    AudioWorkletNode: class { port = {close() {}}; connect() {} disconnect() {} }
  });
  clock.resume = async () => {};
  clock.audioWorklet = {async addModule() {}};
  clock.createMediaStreamSource = () => ({connect() {}, disconnect() {}});
  await run("updateMicrophones()");
  const select = element("mic-source");
  assert.deepEqual(select.options.map(option => option.text), ["System default", "USB mic"]);
  select.value = "usb-private";
  await run("beginMic()");
  assert.equal(request.audio.deviceId.exact, "usb-private");
  assert.equal(select.disabled, true);
  assert.equal(run('logs.find(row => row.type === "microphone.started").sample_rate_hz'), 48000);
  assert.doesNotMatch(run("JSON.stringify(logs)"), /usb-private/);
  run("endMic()");
  assert.equal(select.disabled, false);
  assert.equal(track.stopped, true);
});
