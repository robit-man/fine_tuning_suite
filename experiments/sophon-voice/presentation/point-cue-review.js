(() => {
  const main = document.querySelector("main[data-packet]");
  const packet = main.dataset.packet;
  const cases = [...main.querySelectorAll("[data-case]")];
  const fields = ["event", "start_s", "end_s", "overlaps_speech", "notes"];
  const status = main.querySelector("#status");

  function read(card) {
    return Object.fromEntries(fields.map(name => [name, card.querySelector(`[name=${name}]`).value]));
  }

  for (const card of cases) {
    const storageKey = `phosphor-cue/${packet}/${card.dataset.case}`;
    try {
      const stored = JSON.parse(localStorage.getItem(storageKey) || "{}");
      for (const name of fields) card.querySelector(`[name=${name}]`).value = stored[name] || "";
    } catch {
      status.textContent = "Browser draft storage is unavailable. Download your ratings before closing.";
    }

    function save() {
      try { localStorage.setItem(storageKey, JSON.stringify(read(card))); }
      catch { status.textContent = "Browser draft storage is unavailable. Download your ratings before closing."; }
    }

    card.addEventListener("input", save);
    card.querySelectorAll("button[data-time]").forEach(button => button.addEventListener("click", () => {
      const audio = card.querySelector("audio");
      if (!Number.isFinite(audio.duration)) {
        status.textContent = "Start or seek the recording before marking its position.";
        return;
      }
      const field = card.querySelector(`[name=${button.dataset.time}]`);
      field.value = String(Math.min(audio.duration, Math.round(audio.currentTime * 1000) / 1000));
      status.textContent = `Marked ${Number(field.value).toFixed(3)} s.`;
      save();
    }));
  }

  function cell(value) {
    const safe = /^[=+@\t\r]/.test(value) || /^-[^\d.]/.test(value) ? `'${value}` : value;
    return `"${safe.replaceAll('"', '""')}"`;
  }

  main.querySelector("#export").addEventListener("click", () => {
    const lines = [["packet", "case", ...fields].join(",")];
    for (const card of cases) {
      const ratings = read(card);
      lines.push([packet, card.dataset.case, ...fields.map(name => ratings[name])].map(cell).join(","));
    }
    const link = document.createElement("a");
    const url = URL.createObjectURL(new Blob([lines.join("\r\n") + "\r\n"], {type: "text/csv;charset=utf-8"}));
    link.href = url;
    link.download = `phosphor-cue-${packet.slice(0, 12)}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
})();
