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
    const fragment = new URLSearchParams(location.hash.slice(1));
    if (fragment.has("preview-key")) {
      const url = new URL(location.href);
      url.hash = fragment.get("anchor") || "";
      history.replaceState(history.state, "", url);
    }
    const section = document.getElementById(location.hash.slice(1));
    if (section instanceof HTMLDetailsElement) section.open = true;
  }
  addEventListener("hashchange", revealSection);
  revealSection();

  const share = document.getElementById("copy-share");
  const feedback = document.getElementById("share-feedback");
  let preview;
  let resetLabel;

  function copied() {
    feedback.textContent = "Share link copied";
    share.textContent = "Copied";
    clearTimeout(resetLabel);
    resetLabel = setTimeout(() => { share.textContent = "Copy share link"; }, 2500);
  }

  function selectLink(value) {
    const dialog = document.createElement("dialog");
    dialog.className = "card share-dialog";
    dialog.setAttribute("aria-label", "Copy share link");
    dialog.innerHTML = '<form method="dialog"><label for="share-url">Share link</label><input id="share-url" readonly><div class="actions"><button type="button">Copy</button><button>Close</button></div></form>';
    const input = dialog.querySelector("input");
    input.value = value;
    dialog.addEventListener("close", () => dialog.remove());
    document.body.append(dialog);
    dialog.showModal();
    input.focus();
    input.select();
    const copySelection = () => {
      input.select();
      let written = false;
      try { written = document.execCommand("copy"); } catch {}
      if (written) {
        dialog.close();
        copied();
      } else {
        feedback.textContent = "Select and copy the share link";
      }
    };
    dialog.querySelector('button[type="button"]').addEventListener("click", copySelection);
    copySelection();
  }

  if (share) {
    fetch("/api/preview-share", {method: "POST", cache: "no-store"}).then(async response => {
      if (!response.ok) return;
      preview = new URL((await response.json()).url);
      share.hidden = false;
    }).catch(() => {});

    share.addEventListener("click", async () => {
      if (!preview) return;
      const url = new URL(preview.origin);
      url.pathname = location.pathname;
      url.search = location.search;
      const fragment = new URLSearchParams({"preview-key": preview.hash.slice(1)});
      if (location.hash) fragment.set("anchor", location.hash.slice(1));
      url.hash = fragment.toString();
      try {
        await navigator.clipboard.writeText(url.href);
        copied();
      } catch {
        selectLink(url.href);
      }
    });
    }
}
