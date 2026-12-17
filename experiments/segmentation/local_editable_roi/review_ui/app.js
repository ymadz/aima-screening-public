"use strict";
const el = id => document.getElementById(id);
const labels = {
  pending: "Pending", different: "Different participants", same: "Same participant",
  linkage: "Acquisition or linkage issue", uncertain: "Uncertain"
};
const launch = location.hash.slice(1);
if (launch) sessionStorage.setItem("aimaIdentityToken", launch);
const token = sessionStorage.getItem("aimaIdentityToken");
if (launch) history.replaceState(null, "", "/");
let queue = [];
let current = null;
let revision = null;
let urls = [];
let busy = false;

function node(tag, value, className) {
  const n = document.createElement(tag);
  if (value !== undefined) n.textContent = value;
  if (className) n.className = className;
  return n;
}
function message(id, content, error = false) {
  el(id).textContent = content;
  el(id).dataset.error = String(error);
}
async function request(path, payload) {
  const options = {cache:"no-store", headers:{Authorization: "Bearer " + (token || "")}};
  if (payload) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(path, options);
  if (!response.ok) throw new Error((await response.json()).error);
  return response.headers.get("Content-Type").includes("image/") ? response.blob() : response.json();
}
function imageFor(blob, alt, css) {
  const img = node("img", undefined, css);
  img.alt = alt;
  const url = URL.createObjectURL(blob);
  urls.push(url);
  img.src = url;
  return img;
}
function candidate(person, original, crop) {
  const section = node("section", undefined, "person");
  const heading = node("h2", person.participant);
  heading.append(node("span", "Fold " + person.fold));
  const meta = node("dl", undefined, "meta");
  const fields = [
    ["Filename", person.filename], ["Acquired", person.date + " · " + person.date_source],
    ["Camera", person.camera], ["Original raster", person.dimensions.join(" × ") + " px"]
  ];
  fields.forEach(([name,value]) => meta.append(node("dt",name),node("dd",value)));
  const image = imageFor(original, "Original photograph of " + person.participant, "view");
  const originalCaption = node("p", person.renderer, "caption");
  const controls = node("div", undefined, "crop-tools");
  const cropImage = imageFor(crop, "Nail anatomy crop of " + person.participant);
  const cropPanel = node("div", undefined, "crop");
  cropPanel.tabIndex = 0;
  cropPanel.setAttribute("role", "region");
  cropPanel.setAttribute("aria-label", "Scrollable nail crop for " + person.participant);
  cropPanel.append(cropImage);
  let zoom = 100;
  const label = node("output", "100%");
  label.setAttribute("aria-live", "polite");
  const resize = value => {
    zoom = Math.max(100, Math.min(400, value));
    cropImage.className = "zoom-" + zoom;
    label.value = zoom + "%";
    out.disabled = zoom === 100;
    plus.disabled = zoom === 400;
  };
  const button = (name, action) => {
    const button = node("button", name);
    button.type = "button";
    button.onclick = action;
    return button;
  };
  const out = button("−", () => resize(zoom - 50));
  const plus = button("+", () => resize(zoom + 50));
  out.setAttribute("aria-label", "Zoom out for " + person.participant);
  plus.setAttribute("aria-label", "Zoom in for " + person.participant);
  out.disabled = true;
  controls.append(node("span","Nail crop"), out, plus, button("Reset", () => resize(100)), label);
  section.append(heading, meta, image, originalCaption, controls, cropPanel);
  return section;
}
function navigation() {
  const active = queue.findIndex(row => row.id === current);
  el("previous").disabled = busy || active <= 0;
  el("next").disabled = busy || active >= queue.length - 1;
  el("queue").disabled = busy;
  el("progress").textContent = queue.filter(row => row.decision !== "pending").length +
    " of " + queue.length + " with dispositions";
}
function refreshMenu() {
  el("queue").replaceChildren(...queue.map((row,index) => {
    const option = node("option", (index+1) + " · " + labels[row.decision]);
    option.value = row.id;
    return option;
  }));
  if (current) el("queue").value = current;
}
function renderHistory(events) {
  el("history").replaceChildren(...events.slice().reverse().map(event => {
    const item = node("li");
    item.append(node("strong", labels[event.decision]),
      node("div", event.reviewer + " · " + new Date(event.created_utc).toLocaleString()),
      node("div", event.evidence.replaceAll("_"," ") + " · " + event.notes));
    return item;
  }));
}
async function select(id) {
  if (busy) return;
  busy = true;
  navigation();
  el("decision").hidden = true;
  message("status", "Loading the selected pair…");
  try {
    const [pair,...images] = await Promise.all([
      request("/pair/" + id),
      ...[0,1].flatMap(side => ["original","crop"].map(kind => request("/image/" + id + "/" + side + "/" + kind)))
    ]);
    current = id;
    urls.forEach(url => URL.revokeObjectURL(url));
    urls = [];
    el("comparison").replaceChildren(...pair.people.map((person,i) => candidate(person,images[2*i],images[2*i+1])));
    el("similarity").textContent = pair.hamming + " of 64 pHash bits differ · Flagged at ≤6 bits across participant codes and folds.";
    el("prior").textContent = pair.prior.length ?
      "Historical adjudication on other images for these codes: " +
        pair.prior.map(item => item.decision.replaceAll("_"," ") + " (" + item.date + ", " + item.reviewer + ")").join(", ") :
      "No historical adjudication for this pair of participant codes.";
    renderHistory(pair.history);
    revision = pair.history.at(-1)?.sha256 || null;
    el("decision").reset();
    el("decision").hidden = false;
    message("status", "");
    message("save-status", "");
  } catch (error) {
    message("status", error.message, true);
  } finally {
    busy = false;
    navigation();
    refreshMenu();
  }
}
async function start() {
  try {
    const data = await request("/api/queue");
    queue = data.pairs;
    el("reviewer").textContent = "Reviewer " + data.reviewer + " · Local only";
    el("workspace").hidden = false;
    refreshMenu();
    select(queue.find(row => row.decision === "pending")?.id || queue[0].id);
  } catch (error) {
    message("status", error.message, true);
  }
}
el("queue").onchange = () => select(el("queue").value);
el("previous").onclick = () => select(queue[queue.findIndex(row => row.id === current)-1].id);
el("next").onclick = () => select(queue[queue.findIndex(row => row.id === current)+1].id);
el("decision").onsubmit = async event => {
  event.preventDefault();
  if (busy || !current) return;
  busy = true;
  navigation();
  const button = event.target.querySelector("button[type=submit]");
  button.disabled = true;
  message("save-status", "Checking evidence and saving…");
  try {
    const saved = await request("/decision/" + current, {
      "decision":el("outcome").value, "evidence":el("evidence").value, "notes":el("notes").value,
      "authorized":el("authorized").checked, "previous_sha256":revision
    });
    queue.find(row => row.id === current).decision = saved.decision;
    revision = saved.sha256;
    const pair = await request("/pair/" + current);
    renderHistory(pair.history);
    event.target.reset();
    refreshMenu();
    message("save-status", "Disposition saved. Select the next pair when ready.");
  } catch (error) {
    message("save-status", error.message, true);
  } finally {
    busy = false;
    navigation();
    button.disabled = false;
  }
};
start();
