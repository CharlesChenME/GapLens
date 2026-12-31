"use strict";
const $ = (id) => document.getElementById(id);
const { models, rows, metrics, curve, selected, policy } = window.GAP;
const labels = {
  lora: "Qwen + LoRA",
  base: "Original Qwen",
  probe: "Frozen Qwen + linear",
  trees: "Extra Trees",
  linear: "Linear model",
  gga_only: "GGA only",
  prior: "Training prior",
};
const total = rows.length,
  positives = rows.filter((r) => r[3] >= 3).length;
const fmt = (n, d = 1) =>
  n.toLocaleString("en-US", { maximumFractionDigits: d });
const pct = (n, d = 1) => (n * 100).toFixed(d) + "%";
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const formula = (x) => x.replace(/(\d+)/g, "<sub>$1</sub>");
let view = 1,
  method = "lora",
  pick = rows.findIndex((r) => r[0] === "SM-15898"),
  budget = 0.4,
  idx = -1;
let points = [],
  ranks = [],
  order = [],
  chosen = [],
  missed = [],
  caseFormula = "BiFeO3";
const canvas = $("scatter");
const ctx = canvas.getContext("2d");
const score = (r, v = view, m = method) => r[4 + v][models.indexOf(m)];

function sortedFor(v, m) {
  return rows
    .map((r, i) => i)
    .sort((a, b) => score(rows[b], v, m) - score(rows[a], v, m));
}
function inspect(v, m, fraction) {
  const k = Math.ceil(fraction * total);
  const sorted = sortedFor(v, m);
  const midpoints = [],
    weights = [];
  let hits = 0;
  for (let i = 0; i < total; ) {
    let j = i + 1;
    while (
      j < total &&
      score(rows[sorted[i]], v, m) === score(rows[sorted[j]], v, m)
    )
      j++;
    const share = Math.max(0, Math.min(1, (k - i) / (j - i)));
    for (let n = i; n < j; n++) {
      const index = sorted[n];
      weights[index] = share;
      midpoints[index] = (i + j) / 2 / total;
      if (rows[index][3] >= 3) hits += share;
    }
    i = j;
  }
  return { sorted, k, hits, weights, midpoints };
}
function refreshBudget() {
  const { sorted, k, hits, weights, midpoints } = inspect(view, method, budget);
  order = sorted;
  ranks = midpoints;
  chosen = weights;
  missed = sorted.filter((i) => rows[i][3] >= 3 && chosen[i] < 1);
  idx = -1;
  $("portion").textContent = pct(budget, 0);
  $("invest").textContent = fmt(k) + " / " + fmt(total) + " structures";
  $("precision").textContent = pct(hits / k);
  $("recall").textContent = pct(hits / positives);
  $("good").style.width = pct(hits / positives, 3);
  $("capture").textContent =
    fmt(hits) +
    " of " +
    positives +
    " positives found · " +
    fmt(positives - hits) +
    " missed";
  $("ratio").textContent =
    (hits / k / (positives / total)).toFixed(2) +
    "× the expected hit rate of a random shortlist.";
  $("nextcase").disabled = !missed.length;
  $("nextcase").textContent = missed.length ? "Next miss →" : "None missed";
  $("axisnote").textContent =
    labels[method] +
    " · " +
    (view ? "formula + GGA" : "formula") +
    " · " +
    fmt(total) +
    " entries";
  if (method === "gga_only")
    $("axisnote").textContent = "GGA only · " + fmt(total) + " entries";
  if (method === "prior")
    $("axisnote").textContent = "Training prior · all scores tied";
  draw();
  status();
}
function chooseView(v) {
  view = v;
  if (!view && method === "gga_only") method = "lora";
  for (const button of document.querySelectorAll(
    "#views button,#views2 button",
  ))
    button.setAttribute("aria-pressed", +button.value === v);
  $("method").replaceChildren();
  for (const k of models) {
    if (!metrics[view][k]) continue;
    const o = document.createElement("option");
    o.value = k;
    o.textContent = labels[k];
    o.selected = k === method;
    $("method").append(o);
  }
  refreshBudget();
  comparison();
}
function comparison() {
  $("allmethods").replaceChildren();
  const values = metrics[view];
  for (const k of models) {
    const val = values[k];
    if (!val) continue;
    const tr = document.createElement("tr");
    tr.classList.toggle("active", k === method);
    const { hits, k: n } = inspect(view, k, 0.25);
    for (const text of [
      labels[k],
      val.auc.toFixed(3),
      pct(val.balanced_accuracy),
      val.logloss.toFixed(3),
      pct(hits / n),
    ]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    }
    $("allmethods").append(tr);
  }
  const top = Object.keys(values).sort(
    (k, l) => values[l].auc - values[k].auc,
  )[0];
  const delta = values.lora.auc - values.base.auc;
  $("summary").textContent =
    labels[top] +
    " has the highest observed AUC in this view. The LoRA change from original Qwen is " +
    (delta >= 0 ? "+" : "") +
    delta.toFixed(3) +
    " AUC.";
}
function status() {
  const r = rows[pick];
  $("caseid").innerHTML = formula(r[1]);
  $("caseinfo").textContent =
    r[0] +
    " · HSE " +
    r[3].toFixed(2) +
    " eV · " +
    (chosen[pick] === 1
      ? "Shortlisted"
      : chosen[pick] > 0
        ? "Cutoff tie"
        : "Outside");
}
function draw() {
  if (!ranks.length) return;
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    scale = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  const small = w < 430,
    left = small ? 29 : 39,
    top = 28,
    right = w - 16,
    bottom = h - 46;
  const X = (t) => left + (right - left) * t,
    Y = (y) => bottom - (Math.min(y, 6) / 6) * (bottom - top);
  const limit = X(Math.ceil(total * budget) / total);
  ctx.fillStyle = "#fff4e9";
  ctx.fillRect(left, top, limit - left, bottom - top);
  function line(x1, y1, x2, y2, c, dashed = false) {
    ctx.beginPath();
    ctx.setLineDash(dashed ? [4, 4] : []);
    ctx.strokeStyle = c;
    ctx.lineWidth = 1;
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function text(t, x, y, align = "center", color = "#546581", bold = false) {
    ctx.font =
      (bold ? "600 " : "") +
      (small ? 10 : 11.5) +
      "px -apple-system, Helvetica, sans-serif";
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(t, x, y);
  }
  for (const tick of [0, 1, 2, 3, 4, 5, 6]) {
    line(
      left,
      Y(tick),
      right,
      Y(tick),
      tick === 3 ? "#354a6b" : "#e4e9f1",
      tick === 3,
    );
    text(
      tick === 6 ? "6+" : String(tick),
      left - 9,
      Y(tick) + 3.5,
      "right",
      tick === 3 ? "#1e2b50" : "#546581",
      tick === 3,
    );
  }
  for (const x of [0, 0.25, 0.5, 0.75, 1]) {
    text(pct(x, 0), X(x), bottom + 18);
  }
  line(limit, top, limit, bottom, "#e48458", true);
  text("HSE gap (eV)", left, top - 12, "left");
  text("Model rank · strongest first →", (left + right) / 2, h - 4);
  points = rows.map((r, i) => [X(ranks[i]), Y(r[3])]);
  const radius = small ? 1.82 : 2.55;
  for (const i of order) {
    const [x, y] = points[i];
    ctx.fillStyle =
      chosen[i] === 1 ? "#d55627a6" : chosen[i] > 0 ? "#7541aeb3" : "#335dbe65";
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fill();
  }
  const [x, y] = points[pick];
  ctx.strokeStyle = "#15284c";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(x, y, 6, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = "white";
  ctx.fill();
  ctx.beginPath();
  ctx.arc(x, y, 2.4, 0, Math.PI * 2);
  ctx.fillStyle = "#1d315f";
  ctx.fill();
}
function nearest(e) {
  const box = canvas.getBoundingClientRect();
  const x = e.clientX - box.left,
    y = e.clientY - box.top;
  let best = -1,
    dist = 24;
  points.forEach(([u, v], i) => {
    const d = Math.hypot(u - x, v - y);
    if (d < dist) {
      dist = d;
      best = i;
    }
  });
  return best;
}
canvas.onpointermove = (e) => {
  const i = nearest(e),
    tip = $("tip");
  tip.hidden = i < 0;
  if (i < 0) return;
  const r = rows[i],
    [x, y] = points[i];
  tip.textContent =
    r[1] +
    " · " +
    r[0] +
    " · HSE " +
    r[3].toFixed(2) +
    " eV · score " +
    sigmoid(score(r)).toFixed(3);
  tip.style.left =
    Math.max(0, Math.min(x + 10, canvas.clientWidth - 184)) + "px";
  tip.style.top = Math.max(0, y - 68) + "px";
};
canvas.onpointerleave = () => {
  $("tip").hidden = true;
};
function select(i) {
  if (i >= 0) {
    pick = i;
    draw();
    status();
  }
}
canvas.onclick = (e) => select(nearest(e));
canvas.onkeydown = (e) => {
  if (!e.key.startsWith("Arrow")) return;
  e.preventDefault();
  const step = ["ArrowRight", "ArrowDown"].includes(e.key) ? 1 : -1;
  select(order[(order.indexOf(pick) + step + total) % total]);
};
new ResizeObserver(draw).observe(canvas);
$("nextcase").onclick = () => {
  if (missed.length) select(missed[++idx % missed.length]);
};
$("slider").oninput = (e) => {
  budget = Number(e.target.value) / 100;
  refreshBudget();
};
$("method").onchange = (e) => {
  method = e.target.value;
  refreshBudget();
  comparison();
};
for (const btn of document.querySelectorAll("#views button,#views2 button"))
  btn.onclick = () => chooseView(+btn.value);

function family(f) {
  caseFormula = f;
  $("family").innerHTML = formula(f);
  $("same").replaceChildren();
  document
    .querySelectorAll("#switch-case button")
    .forEach((b) => b.setAttribute("aria-pressed", b.value === f));
  const group = rows
    .map((r, i) => i)
    .filter((i) => rows[i][1] === f)
    .sort((a, b) => rows[a][2] - rows[b][2]);
  for (const i of group) {
    const r = rows[i];
    const tr = document.createElement("tr");
    tr.innerHTML =
      "<td><button>" +
      r[0] +
      "</button></td><td>" +
      r[2].toFixed(2) +
      "</td><td>" +
      sigmoid(score(r, 0, "lora")).toFixed(3) +
      "</td><td>" +
      sigmoid(score(r, 1, "lora")).toFixed(3) +
      "</td><td><span class='hitbox " +
      (r[3] >= 3 ? "yes" : "") +
      "'></span>" +
      r[3].toFixed(2) +
      "</td>";
    tr.onclick = () => {
      method = "lora";
      $("method").value = method;
      select(i);
      refreshBudget();
      comparison();
      document.querySelector(".hero").scrollIntoView({ block: "center" });
    };
    $("same").append(tr);
  }
}
document
  .querySelectorAll("#switch-case button")
  .forEach((b) => (b.onclick = () => family(b.value)));
function lossCurve() {
  const end = curve.at(-1)[0],
    px = (e) => 44 + (e / end) * 470,
    py = (v) => 209 - v * 192;
  let s =
    "<svg viewBox='0 0 540 252' role='img' aria-label='Training and validation log loss by epoch'><g font-family='-apple-system,Helvetica,sans-serif' font-size='12' fill='#53637b'>";
  for (const y of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
    s +=
      "<path d='M44 " +
      py(y) +
      "H514' stroke='#dbe3ec'/><text x='32' y='" +
      (py(y) + 4) +
      "' text-anchor='end'>" +
      y.toFixed(1) +
      "</text>";
  }
  for (let i = 0; i <= end; i++)
    s +=
      "<text x='" + px(i) + "' y='229' text-anchor='middle'>" + i + "</text>";
  s +=
    "<text x='279' y='250' text-anchor='middle'>Epoch</text><path d='M" +
    px(selected) +
    " 17V209' stroke='#60719d' stroke-dasharray='4 4'/>";
  for (const [j, color, name] of [
    [1, "#3355b8", "Train"],
    [2, "#ce5327", "Validation"],
  ]) {
    const data = curve.filter((r) => r[j] !== null);
    s +=
      "<polyline fill='none' stroke='" +
      color +
      "' stroke-width='2.5' points='" +
      data.map((r) => px(r[0]) + "," + py(r[j])).join(" ") +
      "'/>";
    for (const r of data)
      s +=
        "<circle cx='" +
        px(r[0]) +
        "' cy='" +
        py(r[j]) +
        "' r='4.4' fill='" +
        color +
        "'><title>Epoch " +
        r[0] +
        " · " +
        name +
        " " +
        r[j].toFixed(4) +
        "</title></circle>";
    s +=
      "<text font-weight='600' fill='" +
      color +
      "' x='" +
      (j === 1 ? 334 : 393) +
      "' y='42'>" +
      name +
      "</text>";
  }
  $("curve").innerHTML = s + "</g></svg>";
  $("checkpoint").textContent =
    "Selected epoch " +
    selected +
    " · validation loss " +
    curve[selected][2].toFixed(3) +
    ". Epoch 0 uses the original model and the same cached input.";
}
let policyModel = "lora";
function renderPolicy() {
  const p = policy[policyModel][Number($("quota").value)];
  for (const button of document.querySelectorAll("#policymethod button")) {
    button.setAttribute("aria-pressed", button.value === policyModel);
  }
  $("quota").setAttribute("aria-valuetext", pct(p.fraction, 0));
  $("quota-text").textContent = fmt(p.calls) + " gaps · " + pct(p.fraction, 0);
  const bars = [
    ["Closest to 0.5", p.balanced_accuracy],
    ["Random selection", p.random_expected],
  ];
  $("policy-bars").innerHTML = bars
    .map(
      ([name, value]) =>
        "<div><span>" +
        name +
        "</span><strong>" +
        pct(value) +
        "</strong><div><i style='width:" +
        pct(value, 4) +
        "'></i></div></div>",
    )
    .join("");
  $("changes").textContent =
    (p.lift > 0 ? "+" : "") +
    (100 * p.lift).toFixed(1) +
    " percentage points vs random. " +
    p.corrected +
    " errors corrected, " +
    p.broken +
    " new errors compared with formula alone.";
}
$("quota").oninput = renderPolicy;
for (const button of document.querySelectorAll("#policymethod button")) {
  button.onclick = () => {
    policyModel = button.value;
    renderPolicy();
  };
}
renderPolicy();
let backend = false;
$("predict").onsubmit = async (e) => {
  e.preventDefault();
  const form = e.currentTarget,
    button = form.querySelector("button");
  const data = new FormData(form);
  const body = { formula: data.get("formula") };
  if (data.get("gga") !== "") body.gga = Number(data.get("gga"));
  button.disabled = true;
  for (const field of form.querySelectorAll("input")) field.disabled = true;
  $("answer").textContent = "Scoring…";
  try {
    const { canonical, z, flags } = window.browserScore(body.formula, body.gga);
    const description =
      canonical +
      (body.gga === undefined ? "" : " | GGA " + body.gga.toFixed(2) + " eV") +
      " · HSE ≥ 3 eV?";
    const linear =
      "Logistic model   " +
      (z >= 0 ? "Yes" : "No") +
      " · Yes score " +
      sigmoid(z).toFixed(3);
    const output = [description, linear];
    if (backend) {
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const result = await r.json();
      if (!r.ok) throw Error(result.error || "Prediction failed.");
      output.push(
        "Qwen + LoRA   " +
          result.decision +
          " · Yes score " +
          result.yes_score.toFixed(3),
        ...result.flags,
      );
    } else output.push(...flags);
    $("answer").textContent = output.join("\n");
  } catch (err) {
    $("answer").textContent = err.message;
  } finally {
    button.disabled = false;
    for (const field of form.querySelectorAll("input")) field.disabled = false;
  }
};
$("predict").oninput = () => {
  $("answer").textContent = "";
};
async function connect() {
  if (!["localhost", "127.0.0.1"].includes(location.hostname)) return;
  try {
    const response = await fetch("/api/status");
    if (!response.ok) return;
    const info = await response.json();
    if (info.app !== "gaplens") return;
    backend = true;
    $("setup").hidden = true;
    $("navlocal").textContent = "Local predictor ↘";
    $("device").textContent = info.device.toUpperCase() + " · offline";
    $("localtitle").textContent = "Logistic model vs Qwen + LoRA";
    $("localcopy").textContent =
      "Enter a flat chemical formula and optionally a GGA electronic gap. The numerical model runs in your browser and the pinned language model on your computer. Each receives the same information.";
    $("predict").querySelector("button").textContent = "Compare →";
  } catch {
    /* browser-only mode */
  }
}
chooseView(1);
family(caseFormula);
lossCurve();
connect();
