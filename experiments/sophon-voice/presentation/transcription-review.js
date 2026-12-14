const packet = document.body.dataset.packet;
const clips = Array.from(document.querySelectorAll("[data-clip]"), element => ({
  id: element.dataset.clip,
  judgment: element.querySelector("[name=judgment]"),
  transcript: element.querySelector("[name=transcript]"),
}));
const storageKey = "voice-transcription-" + packet;
const status = document.querySelector("#transcription-status");
const exportButton = document.querySelector("#export-transcription");

function rows() {
  return clips.map(clip => [clip.id, clip.judgment.value, clip.transcript.value.trim()]);
}

function update() {
  const current = rows();
  const completed = current.filter(row => row[1]).length;
  status.textContent = completed + " of " + clips.length + " clips marked";
  try {
    localStorage.setItem(storageKey, JSON.stringify(current));
  } catch {
    status.textContent += ". This browser could not save your draft.";
  }
}

try {
  const saved = new Map((JSON.parse(localStorage.getItem(storageKey)) || []).map(([id, ...fields]) => [id, fields]));
  for (const clip of clips) {
    const fields = saved.get(clip.id);
    if (fields) {
      [clip.judgment.value, clip.transcript.value] = fields;
    }
  }
} catch {
  // The worksheet remains usable when browser storage is unavailable.
}

for (const clip of clips) {
  clip.transcript.addEventListener("input", () => {
    if (clip.transcript.value.trim() && !clip.judgment.value) clip.judgment.value = "heard";
    update();
  });
  clip.judgment.addEventListener("change", update);
}

function csvCell(value) {
  const safeValue = /^[\s]*[=+@-]/.test(value) ? "'" + value : value;
  return '"' + safeValue.replaceAll('"', '""') + '"';
}

exportButton.addEventListener("click", () => {
  const current = rows();
  const invalid = current.findIndex(([, judgment, transcript]) =>
    (judgment === "heard" && !transcript) || ((!judgment || judgment === "no_words") && transcript));
  if (invalid !== -1) {
    status.textContent = "Check the judgment and transcript for clip " + (invalid + 1) + ".";
    clips[invalid].judgment.focus();
    return;
  }
  const lines = [["packet", "clip", "judgment", "transcript"], ...current.map(row => [packet, ...row])];
  const content = lines.map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  const url = URL.createObjectURL(new Blob([content], {type: "text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "transcription-" + packet + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  update();
});

exportButton.hidden = false;
update();

if (/^\/reports\/[a-z0-9-]+\/index\.html$/.test(location.pathname)) {
  const dashboard = document.createElement("script");
  dashboard.src = "dashboard.js";
  document.head.append(dashboard);
}
