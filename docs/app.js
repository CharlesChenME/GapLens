"use strict";
const $ = (id) => document.getElementById(id);
const { models, rows, metrics, curve, selected, policy } = window.GAP;
const labels = {};
function labelModels() {
  Object.assign(labels, {
    lora: "Qwen + LoRA",
    base: t("Original Qwen", "原始 Qwen"),
    probe: t("Frozen Qwen + linear", "冻结 Qwen + 线性探针"),
    trees: "Extra Trees",
    linear: t("Linear model", "线性模型"),
    gga_only: t("GGA only", "仅 GGA"),
    prior: t("Training prior", "训练集先验"),
  });
}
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
  for (let i = 0; i < total;) {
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
  $("invest").textContent =
    fmt(k) + " / " + fmt(total) + t(" structures", " 个结构");
  $("precision").textContent = pct(hits / k);
  $("recall").textContent = pct(hits / positives);
  $("good").style.width = pct(hits / positives, 3);
  $("capture").textContent = t(
    `${fmt(hits)} of ${positives} positives found · ${fmt(positives - hits)} missed`,
    `命中 ${fmt(hits)} / ${positives} 个宽带隙结构，漏掉 ${fmt(positives - hits)} 个`,
  );
  $("ratio").textContent =
    (hits / k / (positives / total)).toFixed(2) +
    t(
      "× the expected hit rate of a random shortlist.",
      " 倍随机筛选预期命中率。",
    );
  $("nextcase").disabled = !missed.length;
  $("slider").setAttribute(
    "aria-valuetext",
    pct(budget, 0) + " · " + $("invest").textContent,
  );
  $("nextcase").textContent = missed.length
    ? t("Next miss →", "下个漏选 →")
    : t("None missed", "无漏选");
  $("axisnote").textContent =
    labels[method] +
    " · " +
    (view ? t("formula + GGA", "化学式 + GGA") : t("formula", "化学式")) +
    " · " +
    fmt(total) +
    t(" entries", " 条");
  if (method === "gga_only")
    $("axisnote").textContent =
      labels[method] + " · " + fmt(total) + t(" entries", " 条");
  if (method === "prior")
    $("axisnote").textContent = t(
      "Training prior · all scores tied",
      "训练集先验 · 所有分数并列",
    );
  document.querySelector(".key .tie").hidden = !chosen.some(
    (k) => k > 0 && k < 1,
  );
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
  const deltaText = (delta >= 0 ? "+" : "") + delta.toFixed(3);
  $("summary").textContent = t(
    `${labels[top]} has the highest observed AUC in this view. The LoRA change from original Qwen is ${deltaText} AUC.`,
    `该输入下 ${labels[top]} 的 AUC 最高。相比原始 Qwen，LoRA 微调后的 AUC 变化为 ${deltaText}。`,
  );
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
      ? t("Shortlisted", "已入选")
      : chosen[pick] > 0
        ? t("Cutoff tie", "截点并列")
        : t("Outside", "未入选"));
}
function draw() {
  if (!ranks.length) return;
  const colors = getComputedStyle(root);
  const css = (key) => colors.getPropertyValue("--" + key).trim();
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
  ctx.fillStyle = css("over");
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
  function text(t, x, y, align = "center", color = css("minor"), bold = false) {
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
      tick === 3 ? css("sub") : css("line"),
      tick === 3,
    );
    text(
      tick === 6 ? "6+" : String(tick),
      left - 9,
      Y(tick) + 3.5,
      "right",
      tick === 3 ? css("text") : css("minor"),
      tick === 3,
    );
  }
  for (const x of [0, 0.25, 0.5, 0.75, 1]) {
    text(pct(x, 0), X(x), bottom + 18);
  }
  line(limit, top, limit, bottom, css("cutoff"), true);
  text(t("HSE gap (eV)", "HSE 带隙 (eV)"), left, top - 12, "left");
  text(
    t("Model rank · strongest first →", "模型排名 · 由高到低 →"),
    (left + right) / 2,
    h - 4,
  );
  points = rows.map((r, i) => [X(ranks[i]), Y(r[3])]);
  const radius = small ? 1.82 : 2.55;
  for (const i of order) {
    const [x, y] = points[i];
    ctx.fillStyle =
      chosen[i] === 1 ? css("vivid") : chosen[i] > 0 ? css("tie") : css("dot");
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fill();
  }
  const [x, y] = points[pick];
  ctx.strokeStyle = css("text");
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(x, y, 6, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = css("panel");
  ctx.fill();
  ctx.beginPath();
  ctx.arc(x, y, 2.4, 0, Math.PI * 2);
  ctx.fillStyle = css("text");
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
    Math.max(0, Math.min(x + 10, canvas.clientWidth - tip.offsetWidth)) + "px";
  tip.style.top = Math.max(0, y - tip.offsetHeight - 8) + "px";
};
canvas.onpointerleave = () => {
  $("tip").hidden = true;
};
function markSelection() {
  for (const row of $("same").rows)
    row.setAttribute(
      "aria-current",
      String(Number(row.dataset.index) === pick),
    );
}
function select(i) {
  if (i >= 0) {
    pick = i;
    markSelection();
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
    tr.querySelector("button").setAttribute(
      "aria-label",
      t(`Inspect ${r[0]} on the map`, `在图中查看 ${r[0]}`),
    );
    tr.dataset.index = String(i);
    tr.onclick = () => {
      method = "lora";
      $("method").value = method;
      select(i);
      refreshBudget();
      comparison();
      $("frame").scrollIntoView({ block: "center" });
      $("scatter").focus({ preventScroll: true });
    };
    $("same").append(tr);
  }
  markSelection();
}
$("art").onclick = () => family("BiFeO3");
document
  .querySelectorAll("#switch-case button")
  .forEach((b) => (b.onclick = () => family(b.value)));
function lossCurve() {
  const end = curve.at(-1)[0],
    px = (e) => 44 + (e / end) * 470,
    py = (v) => 209 - v * 192;
  let s =
    "<svg viewBox='0 0 540 252' role='img' aria-label='" +
    t("Training and validation log loss by epoch", "训练与验证的逐轮对数损失") +
    "'><g font-family='-apple-system,Helvetica,sans-serif' font-size='12' fill='var(--minor)'>";
  for (const y of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
    s +=
      "<path d='M44 " +
      py(y) +
      "H514' stroke='var(--line)'/><text x='32' y='" +
      (py(y) + 4) +
      "' text-anchor='end'>" +
      y.toFixed(1) +
      "</text>";
  }
  for (let i = 0; i <= end; i++)
    s +=
      "<text x='" + px(i) + "' y='229' text-anchor='middle'>" + i + "</text>";
  s +=
    "<text x='279' y='250' text-anchor='middle'>" +
    t("Epoch", "训练轮次") +
    "</text><path d='M" +
    px(selected) +
    " 17V209' stroke='var(--sub)' stroke-dasharray='4 4'/>";
  for (const [j, color, name] of [
    [1, "var(--blue)", t("Train", "训练")],
    [2, "var(--orange)", t("Validation", "验证")],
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
        "'><title>" +
        t("Epoch ", "训练轮次 ") +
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
  $("checkpoint").textContent = t(
    `Selected epoch ${selected} · validation loss ${curve[selected][2].toFixed(3)}. Epoch 0 uses the original model and the same cached input.`,
    `选中第 ${selected} 轮，验证损失为 ${curve[selected][2].toFixed(3)}。第 0 轮为原模型在相同缓存输入上的结果。`,
  );
}
let policyModel = "lora";
function renderPolicy() {
  const p = policy[policyModel][Number($("quota").value)];
  for (const button of document.querySelectorAll("#policymethod button")) {
    button.setAttribute("aria-pressed", button.value === policyModel);
  }
  $("quota").setAttribute("aria-valuetext", pct(p.fraction, 0));
  $("quota-text").textContent =
    fmt(p.calls) + t(" gaps · ", " 个带隙 · ") + pct(p.fraction, 0);
  const bars = [
    [t("Closest to 0.5", "最接近 0.5"), p.balanced_accuracy],
    [t("Random selection", "随机选择"), p.random_expected],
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
  const gain = (p.lift > 0 ? "+" : "") + (100 * p.lift).toFixed(1);
  $("changes").textContent = t(
    `${gain} percentage points vs random. ${p.corrected} errors corrected, ${p.broken} new errors compared with formula alone.`,
    `与随机分配相比变化 ${gain} 个百分点。相较只用化学式，修正 ${p.corrected} 个错误，新增 ${p.broken} 个错误。`,
  );
}
$("quota").oninput = renderPolicy;
for (const button of document.querySelectorAll("#policymethod button")) {
  button.onclick = () => {
    policyModel = button.value;
    renderPolicy();
  };
}
let backend = false,
  prediction = null;
function translate(text) {
  if (!zh) return text;
  return (
    {
      "Use a flat integer formula with element symbols, such as Al2O3.":
        "请输入元素符号和正整数构成的化学式，例如 Al2O3。",
      "Use a GGA gap of 0 to 50 eV.": "请输入 0 到 50 eV 之间的 GGA 带隙。",
      "Above the maximum GGA input in training.":
        "输入的 GGA 带隙超出训练范围。",
      "Identical formulas receive identical scores.":
        "只用化学式时，同一成分的分数相同。",
      "All polymorphs of this formula receive the same input.":
        "该化学式的所有多晶型得到相同输入。",
      "This composition occurs in training.": "训练集中出现过该成分。",
      "D is mapped to H.": "已将 D 映射为 H。",
      "Deuterium is mapped to hydrogen.": "已将氘映射为氢。",
      "Longer formula than any in training.": "化学式的长度超出训练范围。",
    }[text] ||
    text.replace("Outside training elements: ", "训练集未包含该元素 — ")
  );
}
function showPrediction() {
  if (!prediction) return;
  if (prediction.error) {
    $("answer").textContent = translate(prediction.error);
    return;
  }
  const { body, canonical, z, result, flags } = prediction;
  const decision = (value) => (value ? t("Yes", "是") : t("No", "否"));
  const chosen = [
    canonical +
      (body.gga === undefined ? "" : " · GGA " + body.gga.toFixed(2) + " eV") +
      " · HSE ≥ 3 eV?",
    t("Logistic model   ", "逻辑回归　") +
      decision(z >= 0) +
      t(" · Yes score ", " · Yes 分数 ") +
      sigmoid(z).toFixed(3),
  ];
  if (result)
    chosen.push(
      "Qwen + LoRA   " +
        decision(result.decision === "Yes") +
        t(" · Yes score ", " · Yes 分数 ") +
        result.yes_score.toFixed(3),
    );
  chosen.push(...(result ? result.flags : flags).map(translate));
  $("answer").textContent = chosen.join("\n");
}
$("predict").onsubmit = async (e) => {
  e.preventDefault();
  const form = e.currentTarget,
    button = form.querySelector("button");
  const data = new FormData(form);
  const body = { formula: data.get("formula") };
  if (data.get("gga") !== "") body.gga = Number(data.get("gga"));
  button.disabled = true;
  for (const field of form.querySelectorAll("input")) field.disabled = true;
  $("answer").textContent = t("Scoring…", "计算中…");
  try {
    const { canonical, z, flags } = window.browserScore(body.formula, body.gga);
    let result = null;
    if (backend) {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      result = await response.json();
      if (!response.ok)
        throw Error(result.error || t("Prediction failed.", "预测失败。"));
    }
    prediction = { canonical, z, flags, body, result };
    showPrediction();
  } catch (err) {
    prediction = { error: err.message };
    showPrediction();
  } finally {
    button.disabled = false;
    for (const field of form.querySelectorAll("input")) field.disabled = false;
  }
};
$("predict").oninput = () => {
  prediction = null;
  $("answer").textContent = "";
};
function connected() {
  $("setup").hidden = true;
  $("navlocal").textContent = t("Local predictor ↘", "本地预测 ↘");
  $("device").textContent =
    backend.device.toUpperCase() + t(" · offline", " · 离线");
  $("localtitle").textContent = t(
    "Logistic model vs Qwen + LoRA",
    "逻辑回归与 Qwen + LoRA",
  );
  $("localcopy").textContent = t(
    "Enter a chemical formula and an optional GGA band gap. The numerical model runs in your browser and Qwen runs on your computer. Each receives the same information.",
    "输入化学式，可选填 GGA 带隙。浏览器内的数值模型和本机上的 Qwen 接收相同输入。",
  );
  $("predict").querySelector("button").textContent = t("Compare →", "对比 →");
}
async function connect() {
  if (!["localhost", "127.0.0.1"].includes(location.hostname)) return;
  try {
    const response = await fetch("/api/status");
    if (!response.ok) return;
    const info = await response.json();
    if (info.app !== "gaplens") return;
    backend = info;
    connected();
  } catch {
    /* browser-only mode */
  }
}
function language() {
  document.title = t(
    "GapLens · Band gap screening with Qwen2.5 and LoRA",
    "GapLens · 用 Qwen2.5 与 LoRA 筛选带隙",
  );
  labelModels();
  chooseView(view);
  family(caseFormula);
  lossCurve();
  renderPolicy();
  showPrediction();
  if (backend) connected();
}
dark.addEventListener("change", draw);
startLocale(language);
language();
connect();
