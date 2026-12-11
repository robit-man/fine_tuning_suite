"use strict";

{
  const scaleKey = "voice-evaluation-scale";
  const steps = [...document.querySelectorAll("[data-scale-step]")];
  let scale = 100;
  try { scale = Number(localStorage.getItem(scaleKey)) || scale; } catch {}
  function setScale(value) {
    scale = Math.max(70, Math.min(150, value));
    document.body.style.zoom = scale + "%";
    document.getElementById("scale-level").textContent = scale + "%";
    for (const button of steps) button.disabled = Number(button.dataset.scaleStep) < 0 ? scale === 70 : scale === 150;
    try { localStorage.setItem(scaleKey, String(scale)); } catch {}
  }
  for (const button of steps) button.addEventListener("click", () => setScale(scale + Number(button.dataset.scaleStep)));
  if (steps.length) setScale(scale);

  function revealSection() {
    const section = document.getElementById(location.hash.slice(1));
    if (section instanceof HTMLDetailsElement) section.open = true;
  }
  addEventListener("hashchange", revealSection);
  revealSection();

  const share = document.getElementById("copy-share");
  const feedback = document.getElementById("share-feedback");
  const target = document.documentElement.dataset.observatoryState ? "api/preview-share?view=training" : "api/preview-share";
  fetch(target, {cache: "no-store"}).then(async response => {
    if (response.ok && (await response.json()).available) share.hidden = false;
  }).catch(() => {});

  share.addEventListener("click", async () => {
    share.disabled = true;
    const link = fetch(target, {method: "POST", cache: "no-store"}).then(async response => {
      if (!response.ok) throw new Error("Share link unavailable");
      return (await response.json()).url;
    });
    try {
      if (navigator.clipboard?.write && window.ClipboardItem) {
        const content = link.then(value => new Blob([value], {type: "text/plain"}));
        await navigator.clipboard.write([new ClipboardItem({"text/plain": content})]);
      } else {
        await navigator.clipboard.writeText(await link);
      }
      feedback.textContent = "Share link copied";
      share.textContent = "Copied";
    } catch {
      try {
        const value = await link;
        const dialog = document.createElement("dialog");
        dialog.className = "card share-dialog";
        dialog.setAttribute("aria-label", "Copy share link");
        dialog.innerHTML = '<form method="dialog"><label for="share-url">Share link</label><input id="share-url" readonly><div class="actions"><button>Close</button></div></form>';
        const input = dialog.querySelector("input");
        input.value = value;
        dialog.addEventListener("close", () => dialog.remove());
        document.body.append(dialog);
        dialog.showModal();
        input.focus();
        input.select();
        feedback.textContent = "Select and copy the share link";
      } catch {
        feedback.textContent = "Share link unavailable";
        share.textContent = "Try again";
      }
    } finally {
      share.disabled = false;
      setTimeout(() => { share.textContent = "Copy share link"; }, 2500);
    }
  });
}
