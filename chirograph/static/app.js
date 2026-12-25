const $ = (selector) => document.querySelector(selector);
const MAX_KNOWN = 5;
const KNOWN = "#2450c8", INK = [22, 35, 59], DIFFERS = [207, 27, 63];

const state = { known: [], questioned: null, truth: null, selected: 0, layout: "over", result: null };
let request = 0;

/* ---------- collecting signatures ---------- */

const readFile = (file) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result);
  reader.onerror = () => reject(new Error(`${file.name} could not be read.`));
  reader.readAsDataURL(file);
});

function add(target, images) {
  state.truth = null;
  if (target === "known") {
    const room = MAX_KNOWN - state.known.length;
    state.known.push(...images.slice(0, room));
    if (images.length > room) showError(`Only ${MAX_KNOWN} known signatures fit. Remove one to add another.`);
  } else {
    state.questioned = images[0];
  }
  changed();
}

function changed() {
  state.result = null;
  state.selected = Math.min(state.selected, Math.max(0, state.known.length - 1));
  renderInputs();
  compare();
}

function slip(src, label, onRemove, onPick, pressed) {
  const item = document.createElement(onPick ? "li" : "div");
  item.className = "slip";
  const frame = document.createElement(onPick ? "button" : "div");
  frame.className = onPick ? "pick" : "sheet";
  if (onPick) {
    frame.type = "button";
    frame.title = "Lay this one on the table";
    frame.setAttribute("aria-pressed", pressed);
    frame.onclick = onPick;
  }
  const image = new Image();
  image.src = src;
  image.alt = label;
  frame.append(image);
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "remove";
  remove.textContent = "×";
  remove.setAttribute("aria-label", `Remove ${label.toLowerCase()}`);
  remove.onclick = onRemove;
  item.append(frame, remove);
  return item;
}

function renderInputs() {
  $("#known").replaceChildren(...state.known.map((src, i) => slip(
    src, `Known signature ${i + 1}`,
    () => { state.known.splice(i, 1); state.truth = null; changed(); },
    () => { state.selected = i; renderInputs(); draw(); },
    i === state.selected,
  )));
  $("#questioned").replaceChildren(...(state.questioned ? [slip(
    state.questioned, "Signature to check",
    () => { state.questioned = null; state.truth = null; changed(); },
  )] : []));
  $('[data-target="known"]').hidden = state.known.length >= MAX_KNOWN;
  $('[data-target="questioned"] span').textContent = state.questioned ? "or drop one here to replace it" : "or drop it here";
}

const picker = $("#file");
document.querySelectorAll(".add").forEach((zone) => {
  const { target } = zone.dataset;
  zone.querySelector('[data-action="draw"]').onclick = () => openPad(target);
  zone.querySelector('[data-action="file"]').onclick = () => {
    picker.multiple = target === "known";
    picker.value = "";
    picker.onchange = () => addFiles(target, picker.files);
    picker.click();
  };
});
for (const target of ["known", "questioned"]) {
  const group = $(`#${target}-group`), zone = group.querySelector(".add");
  group.addEventListener("dragover", (event) => { event.preventDefault(); zone.classList.add("over"); });
  group.addEventListener("dragleave", () => zone.classList.remove("over"));
  group.addEventListener("drop", (event) => {
    event.preventDefault();
    zone.classList.remove("over");
    addFiles(target, event.dataTransfer.files);
  });
}

async function addFiles(target, files) {
  const images = [...files].filter((file) => file.type.startsWith("image/"));
  if (!images.length) return showError("That isn’t an image. Use a PNG or JPEG.");
  try {
    add(target, await Promise.all(images.map(readFile)));
  } catch (error) {
    showError(error.message);
  }
}

/* ---------- drawing pad ---------- */

const pad = $("#pad"), padCanvas = $("#pad-canvas"), pen = padCanvas.getContext("2d");
let padTarget = "known", last = null;

function clearPad() {
  pen.clearRect(0, 0, padCanvas.width, padCanvas.height);
  $("#pad-use").disabled = true;
}
function openPad(target) {
  padTarget = target;
  $("#pad-title").textContent = target === "known" ? "Draw a known signature" : "Draw the signature to check";
  clearPad();
  pad.showModal();
}
function padPoint(event) {
  const box = padCanvas.getBoundingClientRect();
  return [(event.clientX - box.left) * padCanvas.width / box.width, (event.clientY - box.top) * padCanvas.height / box.height];
}
padCanvas.addEventListener("pointerdown", (event) => {
  padCanvas.setPointerCapture(event.pointerId);
  last = padPoint(event);
  stroke(last);
});
padCanvas.addEventListener("pointermove", (event) => {
  if (!last) return;
  for (const step of event.getCoalescedEvents?.() ?? [event]) stroke(padPoint(step));
});
for (const type of ["pointerup", "pointercancel"]) padCanvas.addEventListener(type, () => { last = null; });
function stroke(to) {
  Object.assign(pen, { lineWidth: 7, lineCap: "round", lineJoin: "round", strokeStyle: "#16233b" });
  pen.beginPath();
  pen.moveTo(...last);
  pen.lineTo(...to);
  pen.stroke();
  last = to;
  $("#pad-use").disabled = false;
}
$("#pad-clear").onclick = clearPad;
$("#pad-cancel").onclick = () => pad.close();
$("#pad-use").onclick = () => { pad.close(); add(padTarget, [padCanvas.toDataURL("image/png")]); };

/* ---------- comparing ---------- */

async function call(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("The checker isn’t running. Start it again with “python -m chirograph.server”.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The check failed. Try different images.");
  return body;
}

const setBusy = (busy) => ["#surface", "#result"].forEach((id) => $(id).classList.toggle("busy", busy));

async function compare() {
  const id = ++request;
  if (!state.known.length || !state.questioned) return render();
  setBusy(true);
  try {
    const result = await call("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ references: state.known, questioned: state.questioned }),
    });
    if (id !== request) return;
    const load = (src) => new Promise((resolve) => { const i = new Image(); i.onload = () => resolve(i); i.src = src; });
    result.referenceImages = await Promise.all(result.reference_ink.map(load));
    result.questionedImage = await load(result.questioned_ink);
    if (id !== request) return;
    state.result = result;
    state.selected = result.reference_scores.indexOf(Math.max(...result.reference_scores));
    hideError();
    renderInputs();
  } catch (error) {
    if (id !== request) return;
    showError(error.message);
  }
  render();
}

document.querySelectorAll("[data-example]").forEach((button) => {
  button.onclick = async () => {
    const id = ++request;
    try {
      const example = await call(`/api/example?kind=${button.dataset.example}&script=${$("#script").value}`);
      if (id !== request) return;
      Object.assign(state, {
        known: example.references,
        questioned: example.questioned,
        truth: { genuine: "a genuine signature", forged: "a skilled forgery", other: "a different person’s signature" }[button.dataset.example],
      });
      changed();
    } catch (error) {
      showError(error.message);
    }
  };
});

/* ---------- results ---------- */

const showError = (message) => { $("#error").textContent = message; $("#error").hidden = false; };
const hideError = () => { $("#error").hidden = true; };

const share = (value) => value < 0.005 ? "Fewer than 1%" : `${value > 0.995 ? "More than 99" : Math.round(value * 100)}%`;

function render() {
  const { result, truth } = state;
  setBusy(false);
  $("#empty").hidden = Boolean(result);
  $("#view").hidden = $("#result").hidden = !result;
  draw();
  if (!result) return;
  $("#result").dataset.verdict = result.verdict;
  $("#verdict").textContent = { genuine: "Likely genuine", forged: "Likely forged", unclear: "Too close to call" }[result.verdict];
  $("#reason").textContent = {
    genuine: `${share(result.forged_above)} of skilled forgeries score this high.`,
    forged: `${share(result.genuine_below)} of genuine signatures score this low.`,
    unclear: `${share(result.genuine_below)} of genuine signatures score this low, and ${share(result.forged_above).toLowerCase()} of skilled forgeries score this high. Add more known signatures, or have a person look.`,
  }[result.verdict];
  $("#truth").hidden = !truth;
  $("#truth").textContent = truth ? `This example is ${truth}.` : "";
  drawRuler(result);
}

function tinted(image, color) {
  // The server sends white ink on black; turn brightness into opacity.
  const canvas = new OffscreenCanvas(image.width, image.height), context = canvas.getContext("2d");
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, image.width, image.height);
  for (let i = 0; i < pixels.data.length; i += 4) {
    const alpha = pixels.data[i];
    if (!alpha) { pixels.data[i + 3] = 0; continue; }
    const [r, g, b] = color((i / 4) % image.width, Math.floor(i / 4 / image.width));
    pixels.data.set([r, g, b, alpha], i);
  }
  context.putImageData(pixels, 0, 0);
  return canvas;
}

function sampler(grid, width, height) {
  // Bilinear, so the colour changes along a stroke instead of in visible blocks.
  const rows = grid.length, cols = grid[0].length, clamp = (v, max) => Math.max(0, Math.min(max, v));
  return (x, y) => {
    const u = clamp((x / width) * cols - 0.5, cols - 1), v = clamp((y / height) * rows - 0.5, rows - 1);
    const c = Math.floor(u), r = Math.floor(v), c1 = Math.min(c + 1, cols - 1), r1 = Math.min(r + 1, rows - 1);
    const top = grid[r][c] * (1 - u + c) + grid[r][c1] * (u - c), bottom = grid[r1][c] * (1 - u + c) + grid[r1][c1] * (u - c);
    return top * (1 - v + r) + bottom * (v - r);
  };
}

function draw() {
  const canvas = $("#overlay"), context = canvas.getContext("2d"), { result, layout, selected } = state;
  canvas.height = layout === "apart" && result ? 768 : 384;
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!result) return canvas.setAttribute("aria-label", "No comparison yet");
  const known = result.referenceImages[selected], questioned = result.questionedImage;
  const at = sampler(result.disagreement[selected], questioned.width, questioned.height);
  const blue = [1, 3, 5].map((i) => parseInt(KNOWN.slice(i, i + 2), 16));
  const mix = (x, y) => { const t = at(x, y) ** 1.5; return INK.map((v, i) => v + (DIFFERS[i] - v) * t); };
  context.globalAlpha = layout === "over" ? 0.5 : 1;
  context.drawImage(tinted(known, () => blue), 0, 0);
  context.globalAlpha = layout === "over" ? 0.85 : 1;
  context.drawImage(tinted(questioned, mix), 0, layout === "over" ? 0 : 384);
  context.globalAlpha = 1;
  canvas.setAttribute("aria-label", `Known signature ${selected + 1} and the signature to check, with unmatched strokes in red`);
}

document.querySelectorAll("[data-layout]").forEach((button) => {
  button.onclick = () => {
    state.layout = button.dataset.layout;
    document.querySelectorAll("[data-layout]").forEach((b) => b.setAttribute("aria-pressed", b === button));
    draw();
  };
});

function drawRuler(result) {
  const W = $("#ruler").clientWidth, BASE = 130, TALL = 100, [low, high] = result.range;
  $("#ruler").setAttribute("viewBox", `0 0 ${W} 190`);
  const x = (value) => ((value - low) / (high - low)) * W;
  const peak = Math.max(...result.genuine_density, ...result.forged_density);
  const shape = (density) => {
    const step = W / density.length;
    const smooth = density.map((v, i) => (2 * v + (density[i - 1] ?? 0) + (density[i + 1] ?? 0)) / 4);
    return `M0 ${BASE}${smooth.map((v, i) => `L${((i + 0.5) * step).toFixed(1)} ${(BASE - (v / peak) * TALL).toFixed(1)}`).join("")}L${W} ${BASE}Z`;
  };
  const needle = Math.max(4, Math.min(W - 4, x(result.score))), cut = x(result.threshold);
  const anchor = needle < 90 ? "start" : needle > W - 90 ? "end" : "middle";
  $("#ruler").innerHTML = `
    <path d="${shape(result.forged_density)}" fill="#cf1b3f" fill-opacity=".28"/>
    <path d="${shape(result.genuine_density)}" fill="#2450c8" fill-opacity=".28"/>
    <line x1="0" x2="${W}" y1="${BASE}" y2="${BASE}" stroke="#16233b"/>
    <line x1="${cut}" x2="${cut}" y1="14" y2="${BASE}" stroke="#16233b" stroke-dasharray="3 5"/>
    <text x="${cut}" y="6" text-anchor="middle">Cut-off</text>
    <path d="M${needle} ${BASE + 3}l-9 16h18z" fill="#16233b"/>
    <text x="${needle}" y="${BASE + 38}" text-anchor="${anchor}" style="font-weight:700">This signature</text>
    <text x="0" y="${BASE + 38}" ${needle < 190 ? 'visibility="hidden"' : ""}>Skilled forgeries</text>
    <text x="${W}" y="${BASE + 38}" text-anchor="end" ${needle > W - 200 ? 'visibility="hidden"' : ""}>Genuine signatures</text>`;
}

addEventListener("resize", () => { if (state.result) drawRuler(state.result); });

renderInputs();
render();
