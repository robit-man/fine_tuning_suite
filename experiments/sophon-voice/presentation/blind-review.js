const pairs = Array.from(document.querySelectorAll(".review-pair"));
const reviewId = document.body.dataset.reviewId;
const criteria = (document.body.dataset.ratingCriteria || "naturalness instruction_adherence").split(" ");
const itemName = document.body.dataset.ratingItem || "pair";
const storageKey = `phosphor-blind-review-${reviewId}`;
const chooser = document.querySelector("#select-pair");
const previous = document.querySelector("#previous-pair");
const next = document.querySelector("#next-pair");
const download = document.querySelector("#download-ratings");
const progress = document.querySelector("#review-progress");
const feedback = document.querySelector("#review-feedback");
let current = 0;

function getFields(pair) {
  const fields = criteria.map(criterion => pair.querySelector(`[data-criterion="${criterion}"]`));
  return { fields, notes: pair.querySelector("textarea[name=notes]") };
}

function readPair(pair) {
  const { fields, notes } = getFields(pair);
  const available = !pair.querySelector(".review-ratings").disabled;
  const votes = fields.map(field => available ? field.querySelector("input:checked").value : "");
  return [...votes, notes.value];
}

function save() {
  const drafts = Object.fromEntries(pairs.map(pair => [pair.dataset.case, readPair(pair)]));
  try {
    localStorage.setItem(storageKey, JSON.stringify({ current, drafts }));
  } catch {
    feedback.hidden = false;
    feedback.textContent = "This browser could not save a draft. Download your ratings before closing the page.";
  }
}

function restore() {
  let draft;
  try {
    draft = JSON.parse(localStorage.getItem(storageKey));
  } catch {
    return;
  }
  if (!draft) return;
  if (Number.isInteger(draft.current) && draft.current >= 0 && draft.current < pairs.length) {
    current = draft.current;
  }
  for (const pair of pairs) {
    const saved = draft.drafts?.[pair.dataset.case];
    if (!Array.isArray(saved)) continue;
    const { fields, notes } = getFields(pair);
    fields.forEach((field, index) => {
      const selected = Array.from(field.querySelectorAll("input")).find(input => input.value === saved[index]);
      if (selected) selected.checked = true;
    });
    if (typeof saved[criteria.length] === "string") notes.value = saved[criteria.length];
  }
}

function updateProgress() {
  const complete = pairs.filter(pair => readPair(pair).slice(0, criteria.length).every(Boolean)).length;
  progress.textContent = `${complete} of ${pairs.length} ${itemName}s rated`;
}

function show(index, moveFocus = false) {
  if (index < 0 || index >= pairs.length) return;
  if (current !== index) {
    pairs[current].querySelectorAll("audio").forEach(player => player.pause());
  }
  current = index;
  pairs.forEach((pair, position) => { pair.hidden = position !== current; });
  chooser.value = String(current);
  previous.disabled = current === 0;
  next.disabled = current === pairs.length - 1;
  if (moveFocus) pairs[current].focus();
}

function csvCell(text) {
  return `"${text.replaceAll('"', '""')}"`;
}

function exportRatings() {
  const rows = [["case", ...criteria, "notes", "review_id"]];
  for (const pair of pairs) {
    const ratings = readPair(pair);
    const notes = ratings.pop();
    const safeNotes = /^[\s]*[=+@-]/.test(notes) ? `'${notes}` : notes;
    rows.push([pair.dataset.case, ...ratings, safeNotes, reviewId]);
  }
  const contents = rows.map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  const url = URL.createObjectURL(new Blob([contents], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "ratings.csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function navigate(index) {
  show(index, true);
  save();
}

pairs.forEach((pair, index) => {
  chooser.add(new Option(`${itemName[0].toUpperCase()}${itemName.slice(1)} ${index + 1} of ${pairs.length}`, String(index)));
  pair.addEventListener("input", () => {
    save();
    updateProgress();
  });
});
previous.addEventListener("click", () => navigate(current - 1));
next.addEventListener("click", () => navigate(current + 1));
chooser.addEventListener("change", () => navigate(Number(chooser.value)));
download.addEventListener("click", exportRatings);
restore();
show(current);
updateProgress();
document.querySelector("#review-navigation").hidden = false;
progress.hidden = false;
download.hidden = false;
