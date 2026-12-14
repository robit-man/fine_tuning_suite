const element = id => document.getElementById(id);
const reader = element("reader"), group = element("group"), passage = element("passage");
const status = element("recording-status"), stop = element("stop-recording"), download = element("download-recordings");
const directions = {
  confused: "Read as if you are trying to make sense of the situation.",
  enunciated: "Read clearly, with deliberate articulation.",
  happy: "Read with genuine warmth and enjoyment.",
  laughing: "Read with audible amusement while keeping the words intelligible.",
  sad: "Read with quiet disappointment or sadness.",
  whisper: "Read in a whisper, with clear words and natural pauses.",
};
let arms = ["neutral", "directed"];
const textEncoder = new TextEncoder();
const takes = new Map();
let packet, previewUrls = [], capture, exporting = false;
let graded = false;

function configureGradedTakes() {
  arms = Object.keys(packet.take_guidance);
  element("title").textContent = "Graded affect readings";
  element("reading-instructions").textContent =
    "Read each passage at all four grades. Keep the words, microphone position and recording gain fixed. A take runs for up to 24 seconds.";
  download.textContent = "Download complete readings";
  const container = element("reading-takes");
  container.replaceChildren();
  const direction = document.createElement("p");
  direction.id = "direction";
  container.before(direction);
  for (const arm of arms) {
    const take = document.createElement("div");
    take.className = "take";
    const heading = document.createElement("strong");
    heading.textContent = arm[0].toUpperCase() + arm.slice(1) + " take";
    const guidance = document.createElement("p");
    guidance.textContent = packet.take_guidance[arm];
    const button = document.createElement("button");
    button.type = "button";
    button.className = "primary";
    button.id = "record-" + arm;
    const player = document.createElement("audio");
    player.id = "play-" + arm;
    player.setAttribute("aria-label", "Play " + arm + " take");
    player.controls = true;
    player.hidden = true;
    take.append(heading, guidance, button, player);
    container.append(take);
  }
}

function wav(chunks, rate, length) {
  const header = new ArrayBuffer(44);
  const bytes = new Uint8Array(header), view = new DataView(header);
  for (const [offset, marker] of [[0, "RIFF"], [8, "WAVEfmt "], [36, "data"]]) bytes.set(textEncoder.encode(marker), offset);
  view.setUint32(4, 36 + length, true);
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, 2 * rate, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  view.setUint32(40, length, true);
  return new Blob([header, ...chunks], {type: "audio/wav"});
}

function archive(entries) {
  const parts = [];
  for (const [path, file] of entries) {
    const header = new Uint8Array(512);
    const field = (position, text) => header.set(textEncoder.encode(text), position);
    const number = (position, width, value) => field(position, value.toString(8).padStart(width - 1, "0") + "\0");
    field(0, path);
    number(100, 8, 0o644);
    number(108, 8, 0);
    number(116, 8, 0);
    number(124, 12, file.size);
    number(136, 12, Math.floor(Date.now() / 1000));
    header.fill(32, 148, 156);
    field(156, "0");
    field(257, "ustar\0" + "00");
    field(148, header.reduce((sum, byte) => sum + byte, 0).toString(8).padStart(6, "0") + "\0 ");
    parts.push(header, file, new Uint8Array((512 - file.size % 512) % 512));
  }
  return new Blob([...parts, new Uint8Array(1024)], {type: "application/x-tar"});
}

const readerCode = () => reader.value.trim().toLowerCase();
const validReader = () => /^[a-z0-9][a-z0-9_-]{0,39}$/.test(readerCode());
const groupCases = () => packet.cases.filter(row => row.split === group.value);
const current = () => groupCases().find(row => row.id === passage.value);
const keyFor = (id, take) => id + "/" + take;
const paired = () => groupCases().filter(row => arms.every(take => takes.has(keyFor(row.id, take))));

function controls() {
  reader.disabled = Boolean(capture) || exporting || takes.size > 0;
  group.disabled = reader.disabled;
  passage.disabled = Boolean(capture) || exporting;
  stop.disabled = !capture?.node || capture.stopping;
  for (const arm of arms) element(`record-${arm}`).disabled = Boolean(capture) || exporting || !validReader();
  download.disabled = Boolean(capture) || exporting || !paired().length;
  const takeCount = graded ? "all four takes" : "both takes";
  element("pair-count").textContent = `${paired().length} of ${groupCases().length} passages have ${takeCount}.`;
}

function display() {
  const row = current();
  element("text").textContent = row.text;
  element("direction").textContent = (graded ? packet.directions : directions)[row.style];
  for (const url of previewUrls) URL.revokeObjectURL(url);
  previewUrls = [];
  for (const arm of arms) {
    const saved = takes.get(keyFor(row.id, arm));
    const player = element(`play-${arm}`);
    player.hidden = !saved;
    if (saved) {
      const url = URL.createObjectURL(saved.audio);
      previewUrls.push(url);
      player.src = url;
    } else {
      player.removeAttribute("src");
    }
    element(`record-${arm}`).textContent = `${saved ? "Retake" : "Record"} ${arm}`;
  }
  controls();
}

function chooseGroup() {
  passage.replaceChildren(...groupCases().map(row => new Option(row.text.split(/[.!?]/, 1)[0], row.id)));
  display();
}

function release(recording) {
  clearTimeout(recording.timeout);
  recording.stream?.getTracks().forEach(track => track.stop());
  recording.source?.disconnect();
  recording.node?.disconnect();
  recording.context?.close().catch(() => {});
}

function finish(recording, limit) {
  if (recording !== capture) return;
  release(recording);
  capture = undefined;
  if (recording.length < recording.context.sampleRate * 2 * 3 || !recording.signal) {
    status.textContent = "Record at least three seconds of audible speech.";
  } else {
    const rate = recording.context.sampleRate;
    takes.set(keyFor(recording.passage, recording.arm), {
      audio: wav(recording.chunks, rate, recording.length), rate,
    });
    status.textContent = limit ? "Reached 24 seconds. Play the take and check the ending before downloading."
                               : recording.arm[0].toUpperCase() + recording.arm.slice(1) + " take recorded.";
  }
  display();
}

async function record(arm) {
  if (capture || exporting || !validReader()) return;
  const recording = {arm, passage: current().id, chunks: [], length: 0, signal: false};
  capture = recording;
  controls();
  status.textContent = "Opening the microphone…";
  try {
    recording.context = new AudioContext();
    await recording.context.resume();
    const stream = await navigator.mediaDevices.getUserMedia({audio: {
      channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false,
    }});
    recording.stream = stream;
    if (recording !== capture) {
      release(recording);
      return;
    }
    await recording.context.audioWorklet.addModule("recording-worklet.js");
    const node = new AudioWorkletNode(recording.context, "reading-frames");
    const muted = recording.context.createGain();
    muted.gain.value = 0;
    recording.node = node;
    recording.source = recording.context.createMediaStreamSource(stream);
    node.port.onmessage = ({data}) => {
      if (capture !== recording) return;
      if (data instanceof ArrayBuffer) {
        recording.chunks.push(data);
        recording.length += data.byteLength;
        if (!recording.signal) recording.signal = new Uint8Array(data).some(Boolean);
      } else if (data.finished) {
        finish(recording, data.limit);
      }
    };
    recording.source.connect(node).connect(muted).connect(recording.context.destination);
    controls();
    status.textContent = `Recording the ${arm} take. Select Stop when you finish reading.`;
  } catch (error) {
    release(recording);
    capture = undefined;
    controls();
    status.textContent = `Microphone unavailable. ${error.message}`;
  }
}

async function exportPairs() {
  if (capture || exporting || !paired().length) return;
  exporting = true;
  controls();
  try {
    const manifest = {registration_sha256: packet.registration_sha256, recordings: []};
    if (packet.protocol) manifest.protocol = packet.protocol;
    const entries = [];
    for (const row of paired()) {
      for (const take of arms) {
        const saved = takes.get(keyFor(row.id, take));
        const path = `audio/${row.id}-${take}.wav`;
        const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", await saved.audio.arrayBuffer()));
        manifest.recordings.push({case: row.id, reader: readerCode(), take, path, sample_rate_hz: saved.rate,
                                  sha256: Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("")});
        entries.push([path, saved.audio]);
      }
    }
    entries.push(["capture.json", new Blob([JSON.stringify(manifest, null, 2) + "\n"])]);
    const url = URL.createObjectURL(archive(entries));
    const link = document.createElement("a");
    link.href = url;
    link.download = `matched-readings-${readerCode()}-${group.value}.tar`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status.textContent = `Downloaded ${manifest.recordings.length / arms.length} complete ${graded ? "passages" : "pairs"}.`;
  } catch (error) {
    status.textContent = `The archive could not be downloaded. ${error.message}`;
  } finally {
    exporting = false;
    controls();
  }
}

try {
  const response = await fetch("registration.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  packet = await response.json();
  graded = packet.protocol === "graded-affect-v1";
  if (graded) configureGradedTakes();
  if (packet.protocol === "matched-whisper-holdout-v1") {
    document.title = "Whisper reference recordings | Voice evaluation";
    element("title").textContent = "Whisper reference recordings";
    element("reading-instructions").textContent =
      "Read each passage once in your usual voice and once in a whisper. Keep the words, microphone position, and gain fixed.";
    group.replaceChildren(new Option("Independent review", "holdout"));
  }
  chooseGroup();
  status.textContent = "Enter your reader code and choose a passage.";
  reader.addEventListener("input", controls);
  group.addEventListener("change", chooseGroup);
  passage.addEventListener("change", display);
  for (const arm of arms) element(`record-${arm}`).addEventListener("click", () => record(arm));
  stop.addEventListener("click", () => {
    capture.stopping = true;
    capture.node.port.postMessage("stop");
    const recording = capture;
    recording.timeout = setTimeout(() => {
      release(recording);
      capture = undefined;
      controls();
      status.textContent = "The recording could not finish. Try this take again.";
    }, 1000);
    controls();
  });
  download.addEventListener("click", exportPairs);
  addEventListener("pagehide", () => {
    if (capture) {
      release(capture);
      capture = undefined;
      controls();
    }
  });
} catch (error) {
  status.textContent = `The registered passages could not be loaded. ${error.message}`;
}
