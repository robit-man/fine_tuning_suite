"use strict";

const element = id => document.getElementById(id);
const SPEECH_RATE = 24000;
const logs = [];
const played = new Map();
const registered = new Map();
let config, audio, microphone, socket, outputRequest, referenceFrames, currentOutput;
let scheduleFrame = 0, fence = 0, latest = [], generation = 0, outputSequence = 0;
let micOpening, micRevision = 0;

function record(type, details = {}) {
  const event = { type, browser_elapsed_ms: Math.round(performance.now()), ...details };
  logs.push(event);
  const item = document.createElement("li");
  item.textContent = `${(event.browser_elapsed_ms / 1000).toFixed(2)} s  ${type}` +
    (event.source ? ` · ${event.source}` : "") + (event.reason ? ` · ${event.reason}` : "");
  const recent = element("events");
  recent.prepend(item);
  if (recent.children.length > 12) recent.lastElementChild.remove();
}

function download(name, payload) {
  const href = URL.createObjectURL(payload);
  const link = document.createElement("a");
  link.href = href;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}

function wav(packets, rate) {
  const size = packets.reduce((sum, part) => sum + part.byteLength, 0);
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  for (const [offset, label] of [[0, "RIFF"], [8, "WAVE"], [12, "fmt "], [36, "data"]]) {
    for (let i = 0; i < label.length; i++) view.setUint8(offset + i, label.charCodeAt(i));
  }
  view.setUint32(4, size + 36, true);
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  view.setUint32(40, size, true);
  return new Blob([header, ...packets], {type: "audio/wav"});
}

async function unlock() {
  // Resample the continuous context output once, rather than each network packet.
  audio ??= new AudioContext({sampleRate: SPEECH_RATE});
  await audio.resume();
  return audio;
}

function playbackEvent(type, output, fields = {}) {
  record(type, {source: output.kind, output: output.id, generation: output.generation, ...fields});
}

function silence(kind, through = Infinity) {
  const matches = output => output && (!kind || output.kind === kind) && (output.generation ?? 0) <= through;
  const stopped = new Set();
  if (matches(currentOutput)) stopped.add(currentOutput);
  for (const [source, output] of played) {
    if (!matches(output)) continue;
    played.delete(source);
    stopped.add(output);
    source.stop();
  }
  for (const output of stopped) {
    if (output.cancelled || output.drained) continue;
    output.cancelled = true;
    playbackEvent("playback.cancelled", output, {scheduled_samples: output.samples, pending_buffers: output.pending});
    output.pending = 0;
  }
  if (!played.size) scheduleFrame = 0;
}

function outputDrained(output) {
  if (output.cancelled || output.drained || !output.complete || output.pending) return;
  output.drained = true;
  if (output.samples) {
    playbackEvent("playback.drained", output, {
      scheduled_samples: output.samples, context_end_ms: Math.round(output.endAt * 1000)
    });
  }
  if (currentOutput === output) output.feedback.textContent = output.doneText;
}

function finishOutput(output) {
  if (output.cancelled) return;
  output.complete = true;
  if (currentOutput === output && output.pending) output.feedback.textContent = "Playing…";
  outputDrained(output);
}

function play(pcm) {
  const output = currentOutput;
  if (!pcm.byteLength || !output || output.cancelled || output.complete) return;
  if (pcm.byteLength % 2) {
    playbackEvent("playback.invalid_pcm", output, {bytes: pcm.byteLength});
    return;
  }
  const view = new DataView(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  const track = audio.createBuffer(1, pcm.byteLength / 2, SPEECH_RATE);
  const buffer = track.getChannelData(0);
  for (let i = 0; i < buffer.length; i++) buffer[i] = view.getInt16(2 * i, true) / 32768;
  const source = audio.createBufferSource();
  source.buffer = track;
  source.connect(audio.destination);
  const now = audio.currentTime;
  const previousEnd = scheduleFrame / SPEECH_RATE;
  const startFrame = previousEnd > now ? scheduleFrame : Math.ceil((now + .035) * SPEECH_RATE);
  const start = startFrame / SPEECH_RATE;
  if (!output.samples) {
    playbackEvent("playback.first_scheduled", output, {
      context_start_ms: Math.round(start * 1000), scheduled_ahead_ms: Math.round((start - now) * 1000)
    });
  } else if (start > previousEnd) {
    playbackEvent("playback.underrun", output, {
      gap_ms: Math.round((start - previousEnd) * 1000), received_samples: output.samples
    });
  }
  source.start(start);
  scheduleFrame = startFrame + track.length;
  output.endAt = scheduleFrame / SPEECH_RATE;
  output.pending++;
  output.samples += buffer.length;
  played.set(source, output);
  source.onended = () => {
    if (!played.delete(source)) return;
    output.pending--;
    outputDrained(output);
  };
  latest.push(pcm);
  element("save-audio").disabled = false;
}

function newOutput(kind, feedback, doneText, turn) {
  latest = [];
  element("save-audio").disabled = true;
  currentOutput = {kind, feedback, doneText, generation: turn, id: ++outputSequence, pending: 0, samples: 0};
  return currentOutput;
}

async function responseOrError(result) {
  if (!result.ok) throw new Error(await result.text());
  return result;
}

async function initialize() {
  try {
    config = await (await responseOrError(await fetch("/api/status"))).json();
    element("route").textContent = `${config.route} · ${config.model}`;
    element("lab-health")?.classList.add("on");
    if (element("lab-health-text")) element("lab-health-text").textContent = "Lab available";
    for (const id of ["voice", "reference", "enroll", "record-ref", "generate", "connect"]) element(id).disabled = false;
    config.voices.forEach(addVoice);
    if (config.segment_pacing_styles?.length) {
      for (const style of config.segment_pacing_styles) {
        element("pacing-style").add(new Option(style[0].toUpperCase() + style.slice(1), style));
      }
      element("segment-pacing").hidden = false;
    }
  } catch {
    element("route").textContent = "Start the live lab server to enable generation and conversation.";
    if (element("lab-health-text")) element("lab-health-text").textContent = "Lab offline";
  }
  try {
    const records = await (await responseOrError(await fetch("results.json"))).json();
    const select = element("registered-case");
    records.examples.forEach((example, offset) => {
      registered.set(String(example.id), example);
      select.add(new Option(`Example ${offset + 1}`, example.id));
    });
    const requested = new URLSearchParams(location.search).get("example");
    if (registered.has(requested)) {
      select.value = requested;
      element("speak-text").value = registered.get(requested).reference;
    }
    registeredButtons(socket?.readyState === WebSocket.OPEN);
  } catch (error) { record("examples.unavailable", {reason: error.message}); }
}

function send(type, fields = {}) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({type, ...fields}));
}

function addVoice(id) {
  const select = element("voice");
  if (Array.from(select.options).some(option => option.value === id)) return;
  select.add(new Option(`Enrolled voice ${select.options.length}`, id));
}

async function enroll(blob) {
  if (!blob) { element("voice-status").textContent = "Choose a reference WAV first."; return; }
  element("voice-status").textContent = "Preparing the voice reference…";
  try {
    const reply = await responseOrError(await fetch("/api/enroll", {method: "POST", body: blob}));
    const voice = await reply.json();
    addVoice(voice.voice);
    element("voice").value = voice.voice;
    send("voice.select", {voice: voice.voice});
    record("voice.enrolled", {profile_sha256: voice.profile_sha256});
    element("voice-status").textContent = "Enrolled voice selected for new requests.";
  } catch (error) {
    element("voice-status").textContent = error.message;
  }
}

element("voice").addEventListener("change", () => send("voice.select", {voice: element("voice").value}));
element("enroll").addEventListener("click", () => enroll(element("reference").files[0]));

function selectedPacing() {
  const style = element("pacing-style").value;
  return style ? {style, strength: Number(element("pacing-strength").value)} : null;
}

function updatePacing() {
  const segment_pacing = selectedPacing();
  element("pacing-strength").disabled = !segment_pacing;
  send("pacing.select", {segment_pacing});
}

element("pacing-style").addEventListener("change", updatePacing);
element("pacing-strength").addEventListener("input", event => {
  element("pacing-amount").textContent = Number(event.target.value).toFixed(2);
});
element("pacing-strength").addEventListener("change", updatePacing);

element("speech").addEventListener("submit", async event => {
  event.preventDefault();
  await unlock();
  send("response.stop");
  send("mic.stopped");
  outputRequest?.abort();
  const controller = new AbortController();
  outputRequest = controller;
  silence();
  const began = performance.now();
  let firstSpeech = true;
  element("stop-speech").disabled = false;
  const feedback = element("speech-status");
  const output = newOutput("direct", feedback, "Generation complete.");
  feedback.textContent = "Generating…";
  const segment_pacing = selectedPacing();
  const word = element("pronunciation-text").value.trim();
  const spokenAs = element("pronunciation-spoken").value.trim();
  const occurrence = element("pronunciation-occurrence").value;
  const pronunciations = word || spokenAs || occurrence
    ? [{text: word, spoken_as: spokenAs, ...(occurrence ? {occurrence: Number(occurrence)} : {})}]
    : undefined;
  try {
    const response = await responseOrError(await fetch("/api/speech", {
      method: "POST", headers: {"Content-Type": "application/json"}, signal: controller.signal,
      body: JSON.stringify({text: element("speak-text").value, voice: element("voice").value, segment_pacing, pronunciations})
    }));
    const reader = response.body.getReader();
    let pending = new Uint8Array(0);
    while (true) {
      const {value, done} = await reader.read();
      if (done || outputRequest !== controller) break;
      if (firstSpeech) {
        record("direct.first_pcm", {elapsed_ms: Math.round(performance.now() - began), segment_pacing});
        firstSpeech = false;
      }
      const joined = new Uint8Array(pending.length + value.length);
      joined.set(pending);
      joined.set(value, pending.length);
      const end = joined.length - joined.length % 2;
      play(joined.slice(0, end));
      pending = joined.slice(end);
    }
    if (outputRequest === controller) finishOutput(output);
  } catch (error) {
    if (outputRequest === controller) feedback.textContent = error.name === "AbortError" ? "Stopped." : error.message;
  } finally {
    if (outputRequest === controller) outputRequest = undefined;
  }
});
element("stop-speech").addEventListener("click", () => {
  outputRequest?.abort();
  silence("direct");
  element("speech-status").textContent = "Stopped.";
});

async function updateMicrophones() {
  try {
    const devices = await globalThis.navigator?.mediaDevices?.enumerateDevices();
    if (!devices) return;
    const select = element("mic-source");
    const selected = select.value;
    const inputs = devices.filter(device => device.kind === "audioinput" && device.deviceId &&
      !["default", "communications"].includes(device.deviceId));
    select.replaceChildren(new Option("System default", ""), ...inputs.map((device, index) =>
      new Option(device.label || `Microphone ${index + 1}`, device.deviceId)));
    if (inputs.some(device => device.deviceId === selected)) select.value = selected;
  } catch {
    // The system default remains available when enumeration is restricted.
  }
}

function beginMic() {
  if (microphone) return Promise.resolve();
  micOpening ??= openMicrophone(micRevision).finally(() => {
    micOpening = undefined;
    element("mic-source").disabled = Boolean(microphone);
  });
  return micOpening;
}

async function openMicrophone(revision) {
  const select = element("mic-source");
  const selected = select.value;
  select.disabled = true;
  const context = await unlock();
  const constraints = {channelCount: 1, echoCancellation: true};
  if (selected) constraints.deviceId = {exact: selected};
  const stream = await navigator.mediaDevices.getUserMedia({audio: constraints});
  try {
    await context.audioWorklet.addModule("capture-worklet.js");
    if (revision !== micRevision) throw new Error("Microphone request was stopped.");
    const source = context.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(context, "voice-frames");
    const [track] = stream.getAudioTracks();
    if (!track || track.readyState === "ended") throw new Error("The selected microphone is unavailable.");
    node.port.onmessage = event => {
      if (referenceFrames) {
        if (referenceFrames.length < 1200) referenceFrames.push(event.data);
      } else if (socket?.readyState === WebSocket.OPEN && !outputRequest) {
        if (socket.bufferedAmount > 256000) {
          socket.close(1000, "Microphone transport backpressure");
        } else {
          socket.send(event.data);
        }
      }
    };
    source.connect(node);
    node.connect(context.destination);
    microphone = {stream, node, source, track};
    track.addEventListener("ended", () => {
      if (microphone?.track !== track) return;
      endMic();
      element("conversation-status").textContent = "Microphone disconnected. Choose an input and start it again.";
      record("microphone.device_lost");
    }, {once: true});
    element("mic").textContent = "Stop microphone";
    const settings = track.getSettings();
    record("microphone.started", {input: selected ? "selected" : "system_default", sample_rate_hz: settings.sampleRate,
      channels: settings.channelCount, echo_cancellation: settings.echoCancellation, noise_suppression: settings.noiseSuppression,
      auto_gain_control: settings.autoGainControl});
    void updateMicrophones();
  } catch (error) {
    stream.getTracks().forEach(track => track.stop());
    throw error;
  }
}

function endMic() {
  micRevision++;
  if (!microphone) return;
  microphone.stream.getTracks().forEach(track => track.stop());
  microphone.source.disconnect();
  microphone.node.disconnect();
  microphone.node.port.close();
  microphone = undefined;
  element("mic-source").disabled = Boolean(micOpening);
  element("mic").textContent = "Start microphone";
  send("mic.stopped");
  record("microphone.stopped");
}

element("mic").addEventListener("click", async () => {
  try { if (microphone) endMic(); else await beginMic(); }
  catch (error) { element("conversation-status").textContent = error.message; }
});
element("record-ref").addEventListener("click", async () => {
  if (referenceFrames) {
    const frames = referenceFrames;
    referenceFrames = undefined;
    element("record-ref").textContent = "Record reference";
    endMic();
    await enroll(wav(frames, 16000));
    return;
  }
  try {
    referenceFrames = [];
    send("mic.stopped");
    await beginMic();
    element("record-ref").textContent = "Finish and enroll";
    element("voice-status").textContent = "Recording reference. Speak clearly for at least six seconds.";
  } catch (error) {
    referenceFrames = undefined;
    element("voice-status").textContent = error.message;
  }
});

function liveButtons(enabled) {
  for (const id of ["mic", "stop", "queue-text-button", "queue-file", "queue-file-button"]) element(id).disabled = !enabled;
  element("connect").textContent = enabled ? "Disconnect" : "Connect";
  registeredButtons(enabled);
}

function registeredButtons(enabled) {
  const available = enabled && registered.size > 0;
  element("registered-case").disabled = !available;
  element("queue-case-text").disabled = !available;
  const selected = registered.get(element("registered-case").value);
  element("queue-case-audio").disabled = !available || !selected?.tracks.length;
}

function conversationMessage(message) {
  if (message.data instanceof ArrayBuffer) {
    if (message.data.byteLength < 10) return;
    const view = new DataView(message.data);
    if (view.getUint32(0) === generation && generation > fence &&
        currentOutput?.kind === "conversation" && currentOutput.generation === generation) {
      play(new Uint8Array(message.data, 8));
    }
    return;
  }
  const event = JSON.parse(message.data);
  if (!event.type.endsWith(".delta")) record(event.type, event);
  const feedback = element("conversation-status");
  switch (event.type) {
    case "session.ready": liveButtons(true); feedback.textContent = "Connected. Start the microphone or queue an input.";
      send("voice.select", {voice: element("voice").value});
      if (config.segment_pacing_styles?.length) updatePacing();
      break;
    case "input.speech_started":
    case "response.cancel": {
      const through = event.generation ?? generation;
      fence = Math.max(fence, through);
      silence("conversation", through);
      break;
    }
    case "input.committed": generation = event.generation;
      if (!outputRequest) newOutput("conversation", feedback, "Reply complete.", generation);
      feedback.textContent = "Processing turn…";
      element("queue-count").textContent = `${event.queued} waiting`; element("result").textContent = ""; break;
    case "input.text":
      if (event.generation === generation && generation > fence) {
        element("input").textContent = event.text;
        feedback.textContent = "Waiting for the model…";
      }
      break;
    case "response.delta":
      if (event.generation === generation && generation > fence) {
        const result = element("result");
        if (!result.textContent.trim() && event.text.trim()) feedback.textContent = "Generating reply…";
        result.textContent += event.text;
      }
      break;
    case "response.text":
      if (event.generation === generation && generation > fence) element("result").textContent = event.text;
      break;
    case "response.done":
      if (currentOutput?.kind === "conversation" && currentOutput.generation === event.generation) {
        finishOutput(currentOutput);
      }
      break;
    case "queue.updated": element("queue-count").textContent = `${event.count} waiting`; break;
    case "input.rejected": feedback.textContent = event.reason; break;
    case "response.error":
      fence = Math.max(fence, event.generation);
      silence("conversation", event.generation);
      if (event.generation === generation) feedback.textContent = event.reason;
      break;
  }
}

element("connect").addEventListener("click", async () => {
  if (socket) { socket.close(); return; }
  await unlock();
  generation = fence = 0;
  const url = new URL("/api/conversation", window.location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  const connection = new WebSocket(url);
  socket = connection;
  connection.binaryType = "arraybuffer";
  connection.onmessage = conversationMessage;
  connection.onclose = () => {
    socket = undefined;
    endMic(); silence("conversation"); liveButtons(false);
    element("conversation-status").textContent = "Disconnected";
  };
  connection.onerror = () => record("session.connection_error");
});
element("stop").addEventListener("click", () => {
  fence = Math.max(fence, generation);
  silence("conversation");
  send("response.stop");
});
element("queue-text-form").addEventListener("submit", event => {
  event.preventDefault();
  const input = element("queue-text");
  send("queue.text", {text: input.value});
  input.value = "";
});

async function queueRecording(file, caseId = null) {
  const feedback = element("conversation-status");
  if (!file) { feedback.textContent = "Choose a recorded input WAV."; return; }
  try {
    if (file.size > 4_000_000) throw new Error("Choose a WAV under 4 MB");
    const context = await unlock();
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    if (decoded.duration > 25) throw new Error("Use a recording under 25 seconds");
    const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const samples = (await offline.startRendering()).getChannelData(0);
    const bytes = new Uint8Array(samples.length * 2);
    const pcm = new DataView(bytes.buffer);
    samples.forEach((sample, index) => pcm.setInt16(index * 2, Math.max(-32768, Math.min(32767, Math.round(32768 * sample))), true));
    let binary = "";
    for (let i = 0; i < bytes.length; i += 12000) binary += String.fromCharCode(...bytes.subarray(i, i + 12000));
    send("queue.audio", {pcm: btoa(binary), case: caseId});
  } catch (error) { feedback.textContent = error.message; }
}
element("queue-file-button").addEventListener("click", () => queueRecording(element("queue-file").files[0]));
element("registered-case").addEventListener("change", () => registeredButtons(true));
element("queue-case-text").addEventListener("click", () => {
  const selected = registered.get(element("registered-case").value);
  send("queue.text", {text: selected.queue_text || selected.reference, case: String(selected.id)});
});
element("queue-case-audio").addEventListener("click", async () => {
  const selected = registered.get(element("registered-case").value);
  try {
    const clip = await (await responseOrError(await fetch(selected.tracks[0].file))).blob();
    await queueRecording(clip, String(selected.id));
  } catch (error) { element("conversation-status").textContent = error.message; }
});

element("save-receipt").addEventListener("click", () => download("voice-lab-receipt.json",
  new Blob([JSON.stringify({scope: config?.route || "Browser only", exported_at: new Date().toISOString(), events: logs}, null, 2)], {type: "application/json"})));
element("save-audio").addEventListener("click", () => download("voice-lab-output.wav", wav(latest, 24000)));
initialize();
void updateMicrophones();
globalThis.navigator?.mediaDevices?.addEventListener?.("devicechange", updateMicrophones);
