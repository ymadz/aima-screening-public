import { PolygonEditor } from "./editor.js";
import { renderEvaluation } from "./evaluation.js";

const $ = (id) => document.getElementById(id);
const names = { eyelid: "Eyelid", nail: "Fingernail", fusion: "Fusion" };
const model = {
  eyelid: "E4 Robust18 · LightGBM",
  nail: "N_AUG A0/S2 · Original85",
  fusion: "Matched E4 + nail · raw geometric mean",
};
const guidance = {
  eyelid:
    "Trace the visible exposed inner lower eyelid. Exclude eyelid skin, sclera and iris. Retain reflections inside the anatomical outline.",
  nail: "Trace the entire visible nail plate, including the lunula and distal white free edge. Exclude the surrounding skin.",
  central:
    "Inspect the proposed central nail region. Move its vertices or redraw it fully inside the plate. Confirm the region used by the classifier.",
};
const photos = {};
let current = "",
  layer = "",
  shown = "home",
  busy = false,
  guides = {},
  automaticSegmentation = false,
  featuresShown = false;
const editor = new PolygonEditor($("canvas"), (points, closed) => {
  const item = photos[current];
  if (!item) return;
  if (layer === "central") {
    item.central = points;
    item.centralClosed = closed;
  } else {
    item.points = points;
    item.closed = closed;
    item.central = [];
    item.centralClosed = false;
    item.plateOK = false;
  }
  item.confirmed = false;
  updateEditor();
});
const image = (src) =>
  new Promise((resolve, reject) => {
    const i = new Image();
    i.onload = () => resolve(i);
    i.onerror = () => reject(new Error("Unable to display the preview."));
    i.src = src;
  });
function note(text = "") {
  $("notice").textContent = text;
}
async function api(route, data, upload = false) {
  const opt =
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: {
            "Content-Type": upload
              ? "application/octet-stream"
              : "application/json",
          },
          body: upload ? data : JSON.stringify(data),
        };
  const res = await fetch("/api/" + route, { ...opt, cache: "no-store" });
  const result = await res.json();
  if (!res.ok)
    throw new Error(
      result.error || "The local server could not finish this action.",
    );
  return result;
}
async function work(label, fn) {
  if (busy) return;
  busy = true;
  document.querySelector("main").inert = true;
  note(label);
  try {
    await fn();
    note();
  } catch (e) {
    note(e.message);
    $("notice").scrollIntoView({ block: "nearest" });
  } finally {
    busy = false;
    document.querySelector("main").inert = false;
  }
}
function show(id) {
  shown = id;
  document.querySelectorAll(".screen").forEach((s) => (s.hidden = s.id !== id));
  $("steps").hidden = id === "home";
  $("steps").innerHTML = ["acquisition", "segmentation", "results"]
    .map(
      (s, i) =>
        '<span class="' +
        (s === id ? "active" : "") +
        '">' +
        ["Acquisition", "Segmentation", "Results"][i] +
        "</span>",
    )
    .join("");
  note();
  window.scrollTo(0, 0);
}
function renderInputs() {
  $("inputs").innerHTML = "";
  for (const s of ["eyelid", "nail"]) {
    const item = photos[s];
    const card = document.createElement("section");
    card.className = "input-card " + s;
    card.innerHTML =
      "<h2>" +
      names[s] +
      '</h2><p class="muted">' +
      (s === "eyelid"
        ? "Exposed palpebral conjunctiva"
        : "Visible nail plate") +
      "</p>" +
      (item
        ? '<img class="thumb" alt="Selected tissue photograph"><small></small>'
        : "") +
      '<div class="toolbar"><label class="file-button">' +
      (item ? "Replace image" : "Upload original") +
      '<input type="file" aria-label="Upload ' +
      s +
      '" accept="image/*,.dng,.heic,.heif,.tif,.tiff"></label>' +
      '<label class="file-button">Use camera<input type="file" aria-label="Capture ' +
      s +
      '" accept="image/*" capture="environment"></label>' +
      (item ? '<button class="remove">Remove</button>' : "") +
      "</div>";
    if (item) {
      card.querySelector("img").src = item.image;
      card.querySelector("small").textContent =
        item.width + " × " + item.height + " px · " + item.rendering;
      card.querySelector(".remove").onclick = () =>
        work("Removing image…", async () => {
          await drop(s);
          $("same").checked = false;
          renderInputs();
        });
    }
    card.querySelectorAll("input").forEach(
      (input) =>
        (input.onchange = () => {
          const file = input.files[0];
          if (file)
            work("Decoding the original photograph…", async () => {
              const format = file.name.split(".").pop().toLowerCase();
              const next = await api(
                "upload?site=" + s + "&format=" + encodeURIComponent(format),
                file,
                true,
              );
              await drop(s);
              photos[s] = next;
              $("same").checked = false;
              renderInputs();
            });
        }),
    );
    $("inputs").append(card);
  }
  const both = !!(photos.eyelid && photos.nail);
  $("same-label").hidden = !both;
  $("to-editor").disabled =
    !Object.keys(photos).length || (both && !$("same").checked);
}
async function drop(site) {
  if (photos[site]) {
    await api("remove", { token: photos[site].token });
    delete photos[site];
  }
}
function guideText() {
  $("guide-content").innerHTML =
    '<p>Use the iPhone 14 Pro Max with the original case, diffuser setup and approximately 20 cm spacer. Select the 3× camera setting, avoid macro mode and filters, and keep the entire target in focus. The browser can request the rear camera. For control of camera settings, capture in native Camera and upload the unmodified original.</p><div class="guides">' +
    ["eyelid", "nail"]
      .map(
        (s) =>
          '<div class="guide"><h3>' +
          names[s] +
          "</h3><p>" +
          guidance[s] +
          "</p>" +
          (guides[s]
            ? '<img src="' +
              guides[s].overlay +
              '" alt="Reviewed ' +
              s +
              ' outline"><img src="' +
              guides[s].mask +
              '" alt="Corresponding white tissue mask on black">'
            : "") +
          "</div>",
      )
      .join("") +
    "</div>";
}
async function prepare() {
  const config = await api("config");
  automaticSegmentation = config.automaticSegmentation;
  $("demo").hidden = !config.panelDemo;
  if (config.panelDemo) {
    guides = await api("guides");
    for (const [key, id] of [
      ["eyelid", "hero-eye"],
      ["nail", "hero-nail"],
    ]) {
      const im = await image(guides[key].overlay);
      im.alt =
        "Cleared " +
        names[key].toLowerCase() +
        " example with reviewed outline";
      $(id).append(im);
    }
    $("hero-note").textContent =
      "Reviewed tissue examples from the AIMA development cohort.";
  }
  guideText();
}
function updateEditor() {
  const item = photos[current];
  if (!item) return;
  const closed = editor.isClosed();
  $("poly-status").textContent =
    (item.confirmed ? "Confirmed · " : "") +
    editor.getPoints().length +
    " vertices · " +
    (closed ? "Closed outline" : "Open outline");
  $("close-poly").disabled = closed || editor.getPoints().length < 3;
  const canRerun = automaticSegmentation && !item.demo && layer !== "central";
  $("auto-segment").hidden = !canRerun;
  const activeSuggestion = layer !== "central" && !!item.suggested;
  const needsCorrection = activeSuggestion &&
    JSON.stringify(editor.getPoints()) === JSON.stringify(item.suggested);
  const status = $("suggestion-status");
  status.textContent = activeSuggestion
    ? layer === "nail" && closed && !needsCorrection
      ? "Automatic outline edited. Review the boundary before confirming."
      : "Automatic starting outline. Correct it before confirming."
    : layer !== "central" && item.proposalFailed
      ? "No suitable automatic outline. Draw the tissue boundary manually."
      : "";
  status.hidden = !status.textContent;
  $("outline-actions").hidden = !canRerun && !activeSuggestion;
  $("manual-trace").hidden = !activeSuggestion;
  $("confirm").disabled = !closed || needsCorrection;
  $("confirm").textContent =
    layer === "central"
      ? "Confirm central mask"
      : current === "nail"
        ? "Review central region →"
        : "Confirm eyelid mask";
  $("run").disabled = !Object.values(photos).every((p) => p.confirmed);
}
async function requestOutline(item) {
  item.proposalAttempted = true;
  const result = await api("segment", { token: item.token });
  if (!result.points) return false;
  item.points = result.points;
  item.suggested = result.points;
  item.closed = true;
  item.central = [];
  item.centralClosed = false;
  item.plateOK = false;
  item.confirmed = false;
  item.proposalFailed = false;
  return true;
}
async function select(site, region) {
  const item = photos[site];
  current = site;
  layer = region;
  if (!item.bitmap) item.bitmap = await image(item.image);
  if (automaticSegmentation && !item.demo && region !== "central" &&
      !item.points?.length && !item.proposalAttempted) {
    note("Finding a starting outline…");
    try {
      item.proposalFailed = !(await requestOutline(item));
    } catch {
      item.proposalFailed = true;
    }
  }
  const points = region === "central" ? item.central : item.points;
  editor.setImage(item.bitmap, item.width, item.height, points || []);
  if (
    points?.length &&
    !(region === "central" ? item.centralClosed : item.closed)
  ) {
    editor.closed = false;
    editor.draw();
  }
  editor.setPan(false);
  $("pan").setAttribute("aria-pressed", "false");
  mode("overlay");
  $("detail").disabled = !!item.native;
  $("layers").className = "tabs";
  $("layers").innerHTML = "";
  for (const s of Object.keys(photos)) {
    const layers =
      s === "nail" && photos[s].plateOK ? ["nail", "central"] : [s];
    for (const l of layers) {
      const b = document.createElement("button");
      b.textContent = l === "central" ? "Central ROI" : names[s];
      b.setAttribute("aria-selected", String(s === site && l === region));
      b.onclick = () => work("Loading outline…", () => select(s, l));
      $("layers").append(b);
    }
  }
  $("canvas-title").textContent =
    region === "central"
      ? "Reviewed central nail region"
      : names[site] + " image";
  $("pixel-size").textContent = item.width + " × " + item.height + " px";
  $("region-name").textContent =
    region === "central"
      ? "Central nail region"
      : site === "eyelid"
        ? "Exposed conjunctiva"
        : "Full nail plate";
  $("region-guide").textContent = guidance[region];
  updateEditor();
}
function mode(m) {
  editor.setMode(m);
  document
    .querySelectorAll("#view-modes button")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.mode === m)),
    );
}
for (const [m, title] of [
  ["original", "Original"],
  ["overlay", "Overlay"],
  ["mask", "Binary mask"],
  ["isolated", "Isolated ROI"],
]) {
  const b = document.createElement("button");
  b.textContent = title;
  b.dataset.mode = m;
  b.onclick = () => mode(m);
  $("view-modes").append(b);
}
$("confirm").onclick = () =>
  work("Validating the full-resolution mask…", async () => {
    const item = photos[current];
    const data = { token: item.token, points: item.points };
    if (layer === "central") data.central = item.central;
    const r = await api("review", data);
    item.suggested = null;
    if (r.proposal) {
      item.plateOK = true;
      item.central = r.proposal;
      item.centralClosed = true;
      await select("nail", "central");
      return;
    }
    item.confirmed = true;
    editor.setMaskImage(await image(r.mask));
    mode("mask");
    updateEditor();
    const next = Object.keys(photos).find((s) => !photos[s].confirmed);
    if (next && next !== current) await select(next, next);
  });
$("close-poly").onclick = () => editor.close();
$("undo").onclick = () => editor.undo();
$("reset").onclick = () => editor.reset();
$("auto-segment").onclick = () => {
  const site = current;
  return work("Finding a fresh automatic outline…", async () => {
    const button = $("auto-segment");
    button.disabled = true;
    button.textContent = "Segmenting…";
    try {
      const generated = await requestOutline(photos[site]).catch((error) => {
        if (!(error instanceof TypeError)) throw error;
        throw new Error("Automatic segmentation could not finish. Your current outline is unchanged. Try again or trace manually.");
      });
      if (!generated) {
        throw new Error("No suitable automatic outline. Your current outline is unchanged. Try again or trace manually.");
      }
      await select(site, site);
    } finally {
      button.textContent = "Auto-Segment";
      button.disabled = false;
    }
  });
};
$("manual-trace").onclick = () =>
  work("Clearing the automatic outline…", async () => {
    const item = photos[current];
    await api("segment/manual", { token: item.token });
    item.suggested = null;
    editor.reset();
    updateEditor();
  });
$("minus").onclick = () => editor.zoom(1 / 1.4);
$("plus").onclick = () => editor.zoom(1.4);
$("fit-view").onclick = () => editor.fit();
$("detail").onclick = () =>
  work("Loading the full-resolution tissue image…", async () => {
    const item = photos[current];
    const data = await api("detail", { token: item.token });
    item.bitmap = await image(data.image);
    item.native = true;
    editor.image = item.bitmap;
    editor.setMaskImage(editor.mask);
    editor.draw();
    $("detail").disabled = true;
  });
$("pan").onclick = () => {
  const pan = $("pan").getAttribute("aria-pressed") !== "true";
  editor.setPan(pan);
  $("pan").setAttribute("aria-pressed", String(pan));
};
$("same").onchange = renderInputs;
$("start").onclick = () => {
  renderInputs();
  show("acquisition");
};
$("demo").onclick = () =>
  work("Loading the cleared figure pair…", async () => {
    const next = await api("demo", {});
    for (const s of Object.keys(photos)) await drop(s);
    Object.assign(photos, next);
    for (const p of Object.values(photos)) {
      p.closed = true;
      p.centralClosed = true;
    }
    $("same").checked = true;
    renderInputs();
  });
$("to-editor").onclick = () =>
  work("Opening the annotation editor…", async () => {
    show("segmentation");
    const s = Object.keys(photos)[0];
    await select(s, s);
  });
$("back-acq").onclick = () => {
  renderInputs();
  show("acquisition");
};
$("edit-again").onclick = () =>
  work("Opening the outline…", async () => {
    show("segmentation");
    await select(current, layer);
  });
function analysis(site, data) {
  const a = document.createElement("article");
  a.className = "analysis-card";
  const labels = {
    original: "Original",
    overlay: "Anatomical outline",
    mask: "Binary mask",
    isolated: "Isolated tissue",
    central: "Reviewed central region",
    processed:
      site === "nail" ? "224 × 224 model canvas" : "Model tissue pixels",
  };
  const figures = Object.entries(data.views)
    .map(
      ([k, v]) =>
        '<figure><img src="' +
        v +
        '" alt="' +
        labels[k] +
        '"><figcaption>' +
        labels[k] +
        "</figcaption></figure>",
    )
    .join("");
  const hist = data.histograms
    .map(
      (bins, i) =>
        "<div><small>" +
        ["L* · 0 to 100", "a* · −128 to 128", "b* · −128 to 128"][i] +
        '</small><div class="hist" role="img" aria-label="20-bin tissue color histogram">' +
        bins
          .map(
            (n) =>
              '<i style="height:' +
              (100 * n) / Math.max(...bins) +
              '%" title="' +
              n +
              ' pixels"></i>',
          )
          .join("") +
        "</div></div>",
    )
    .join("");
  a.innerHTML =
    "<h3>" +
    names[site] +
    '</h3><div class="view-grid">' +
    figures +
    '</div><div class="analysis-grid"><div><p>Representative tissue colors</p><div class="palette">' +
    data.palette
      .map((c) => '<i style="background:' + c + '" title="' + c + '"></i>')
      .join("") +
    "</div><small>Sampled across tissue lightness deciles 1, 3, 5, 7 and 9.</small><p>Median L*, a*, b* <b>" +
    data.median_lab.map((n) => n.toFixed(1)).join(" / ") +
    "</b></p><small>" +
    data.count.toLocaleString() +
    " pixels · " +
    (site === "nail" ? "reviewed central region" : "exposed conjunctiva") +
    "</small></div><div>" +
    hist +
    "</div></div><details><summary>Extracted model features</summary><small>" +
    (site === "nail"
      ? "576 frozen features projected onto eight fitted components."
      : "18 ordered chromatic features on stored tissue RGB.") +
    '</small><div class="table-wrap"><table>' +
    Object.entries(data.features)
      .map(
        ([k, v]) => "<tr><th>" + k + "</th><td>" + v.toFixed(4) + "</td></tr>",
      )
      .join("") +
    "</table></div></details>";
  $("analysis").append(a);
}
export function interpret(outcomes) {
  const available = Object.keys(outcomes),
    positive = available.filter((k) => outcomes[k].positive);
  const agreement =
    available.length === 1
      ? "One pathway produced a decision."
      : positive.length === 0 || positive.length === available.length
        ? "All three pathways agree."
        : "The pathways disagree.";
  return (
    agreement +
    " " +
    (positive.length
      ? "Pathways reporting Likely Anemic: " +
        positive.map((s) => names[s]).join(", ") +
        "."
      : "No pathway reported Likely Anemic.") +
    " " +
    (outcomes.fusion
      ? "Fusion used the geometric mean of its two matched-model scores."
      : "Fusion requires both sites.") +
    " Displayed scores are rescaled model outputs on a 0–100 scale. Clinical probabilities require calibration."
  );
}
function results(data) {
  $("cards").innerHTML = "";
  $("analysis").innerHTML = "";
  $("result-context").textContent = data.demo
    ? "Panel example · this development participant was included in the separate demo fit."
    : data.registered
      ? "Registered study image · separate demonstration fits."
      : "Individual research screening · full-cohort demonstration models.";
  for (const s of ["eyelid", "nail", "fusion"]) {
    const r = data.results[s],
      card = document.createElement("article");
    card.className = "card " + s;
    card.innerHTML =
      "<h3>" +
      names[s] +
      "</h3>" +
      (r
        ? '<strong class="score">' +
          (r.score * 100).toFixed(2) +
          '</strong><span class="muted"> / 100</span><div class="decision">' +
          (r.positive ? "Likely Anemic" : "Unlikely Anemic") +
          "</div><small>Likely Anemic at or above " +
          (r.threshold * 100).toFixed(2) +
          " on the 0–100 scale</small><details><summary>Exact model values</summary><small>Score " +
          r.score +
          "<br>Cutoff " +
          r.threshold +
          "</small></details>"
        : '<strong class="score">—</strong><b>Unavailable</b><p class="muted">' +
          (s === "fusion"
            ? "Requires both confirmed sites."
            : "No confirmed image supplied.") +
          "</p>") +
      '<span class="model">' +
      model[s] +
      "</span>";
    $("cards").append(card);
  }
  $("interpretation").textContent = interpret(data.results);
  for (const [s, a] of Object.entries(data.analysis)) analysis(s, a);
  show("results");
}
$("run").onclick = () =>
  work("Extracting features and scoring the confirmed regions…", async () => {
    results(
      await api("screen", {
        tokens: Object.fromEntries(
          Object.entries(photos).map(([s, p]) => [s, p.token]),
        ),
        same: $("same").checked,
      }),
    );
  });
$("new").onclick = () =>
  work("Clearing temporary images…", async () => {
    for (const s of Object.keys(photos)) await drop(s);
    editor.setImage(null, 1, 1);
    $("analysis").replaceChildren();
    $("cards").replaceChildren();
    $("interpretation").textContent = "";
    $("same").checked = false;
    renderInputs();
    show("acquisition");
  });
$("evaluation").ontoggle = async () => {
  if ($("evaluation").open && !featuresShown) {
    try {
      renderEvaluation($("evaluation-body"), await api("evaluation"));
      featuresShown = true;
    } catch (e) {
      note(e.message);
    }
  }
};
window.addEventListener("pagehide", () => {
  for (const p of Object.values(photos))
    fetch("/api/remove", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token: p.token }),
      keepalive: true,
    }).catch(() => {});
});
guideText();
prepare().catch((e) => note(e.message));
