// UI controller. Talks to the JSON API and renders the five bench surfaces:
//  1 layout / seat distribution + distributed training
//  2 distributed-vs-centralized per-item comparison + per-glyph predictions
//  3 reprint retrain (2 fixed lines, 6 untouched)
//  4 three-grade verification
//  5 speed benchmark

const $ = (sel) => document.querySelector(sel);
const state = { layout: "pooled", fixedLines: [1, 4], overview: null };

async function api(path, init) {
  const res = await fetch(path, init);
  if (!res.ok) throw new Error(`${path} → ${res.status}`);
  return res.json();
}

const fmt = (x, d = 3) => Number(x).toFixed(d);
const pct = (x) => `${(x * 100).toFixed(0)}%`;
const sci = (x) => Number(x).toExponential(2);

/* ---------- panel 1: layout ---------- */

function renderLayout(data) {
  const grid = $("#seat-grid");
  const colors = ["var(--seat0)", "var(--seat1)", "var(--seat2)"];
  const total = data.seats.reduce((a, b) => a + b, 0) || 1;
  grid.innerHTML = data.seats
    .map((n, i) => {
      const g = data.grades[i] || [];
      const gCount = g.reduce((a, b) => a + b.count, 0) || 1;
      const bar = g
        .map(
          (seg) =>
            `<i style="width:${(seg.count / gCount) * 100}%;background:${
              seg.grade === 1 ? "var(--accent-2)" : seg.grade === 2 ? "var(--warn)" : "var(--bad)"
            }"></i>`,
        )
        .join("");
      return `
      <div class="seat ${n === 0 ? "idle" : ""}">
        <div class="seat-head">
          <span class="seat-name"><span class="dot" style="background:${colors[i]}"></span>训练席 ${i + 1}</span>
          <span class="seat-count">${n} 行 · ${pct(n / total)}</span>
        </div>
        <div class="seat-bar">${bar}</div>
        <div class="seat-grades">
          ${g.map((seg) => `<span class="g${seg.grade}">淡${seg.grade}:${seg.count}</span>`).join("")}
        </div>
      </div>`;
    })
    .join("");
  const notes = {
    pooled: "集中：全部 2400 行塞给训练席 1，席位 2/3 空转。",
    sharded: "均匀：800/800/800 打散到三席，逐批数据并行。",
    skewed: "偏斜：淡化 2/3 的淡字全部归训练席 1，其余分给 2/3。",
  };
  $("#layout-note").textContent = notes[data.kind] || "";
}

/* ---------- panel 2: compare + predictions ---------- */

function renderCompare(cmp) {
  const d = cmp.diff;
  $("#cmp-max").textContent = sci(d.maxAbsDiff);
  $("#cmp-mean").textContent = sci(d.meanAbsDiff);
  $("#cmp-over").textContent = `${d.overTolerance} / ${d.items}`;
  $("#cmp-ms").textContent = `${fmt(cmp.refMs, 0)} / ${fmt(cmp.distMs, 0)} ms`;
  const v = $("#cmp-verdict");
  const pass = d.overTolerance === 0 && d.maxAbsDiff < 0.0006;
  v.textContent = pass ? "全部差 < 0.0006 ✓" : "超差 ✗";
  v.className = "verdict " + (pass ? "pass" : "fail");
}

async function renderPredictions() {
  const out = await api(`/api/predict?layout=${state.layout}&limit=16`);
  const items = out.items;
  const renderText = (s, gold) => {
    // highlight per-char mismatches against gold
    const a = s.split("");
    const g = gold.split("");
    const n = Math.max(a.length, g.length);
    let html = "";
    for (let i = 0; i < n; i++) {
      const same = (a[i] ?? "") === (g[i] ?? "");
      html += `<span class="${same ? "ok" : "bad"}">${escapeHtml(a[i] ?? "·")}</span>`;
    }
    return html;
  };
  const col = (title, side) => `
    <div class="pred-col">
      <header>${title}</header>
      <div class="rows">
        ${items
          .map(
            (it) => `
          <div class="pred-row">
            <span class="badge g${it.grade}">淡${it.grade}</span>
            <span class="txt">${side === "pred" ? renderText(it.predictedText, it.goldText) : escapeHtml(it.goldText)}</span>
            <span class="conf">${side === "pred" ? pct(it.confidence) : "标准"}</span>
          </div>`,
          )
          .join("")}
      </div>
    </div>`;
  $("#pred-cols").innerHTML = col("原始标准字", "gold") + col(`分布式预测 (${out.layout})`, "pred");
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

/* ---------- panel 3: reprint ---------- */

async function runReprint() {
  const body = { correctedLines: state.fixedLines, ignoreLedger: $("#chk-nomask").checked };
  const r = await api("/api/reprint", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const grid = $("#reprint-grid");
  grid.innerHTML = r.lines
    .map((l) => {
      const changed = l.action !== "unchanged-skipped";
      const tagLabel = l.action === "corrected" ? "已更正" : l.action === "new" ? "新增" : "已消费·跳过";
      return `
      <div class="rp-row ${changed ? "changed" : ""}">
        <span class="ln">L${l.lineIndex + 1}</span>
        <span class="txt">${
          l.action === "corrected"
            ? `<s class="was">${escapeHtml(l.before)}</s><span class="arrow">→</span>${escapeHtml(l.correctedText)}`
            : escapeHtml(l.correctedText)
        }</span>
        <span class="tag ${l.action}">${tagLabel}</span>
        <span class="acc">${fmt(l.accBefore, 2)}→${fmt(l.accAfter, 2)} · 权重 ${fmt(l.gradNorm, 2)}</span>
      </div>`;
    })
    .join("");
  $("#reprint-summary").innerHTML =
    `更新行 <b>${r.applied}</b> · 跳过行 <b>${r.skipped}</b>` +
    ` · 重训轮次 <b>${r.epochs}</b>` +
    ` · 未变更行权重放大 <b>${r.skipped === 6 ? "0（已拦截）" : "—"}</b>`;
}

/* ---------- panel 4: grades ---------- */

function renderGrades(v) {
  const describe = {
    1: { name: "等级 1 · 轻微", metric: "可用行 (可用率)", field: "usableAccuracy" },
    2: { name: "等级 2 · 中度", metric: "需核行 (F1)", field: "reviewF1" },
    3: { name: "等级 3 · 最淡", metric: "最低识别分", field: "minRecognition" },
  };
  $("#grade-grid").innerHTML = v.grades
    .map((g) => {
      const d = describe[g.grade] || { name: `等级 ${g.grade}`, metric: "得分", field: "glyphAccuracy" };
      const metricVal = g[d.field];
      return `
      <div class="grade g${g.grade}">
        <h3>${d.name}</h3>
        <div class="lbl">${g.lines} 条留出行 · 验证 ${d.metric}</div>
        <div class="big">${g.grade === 3 ? fmt(metricVal, 3) : pct(metricVal)}</div>
        <div class="big-label">${d.metric}</div>
        <div class="kv"><span>可用率</span><span>${pct(g.usableAccuracy)}</span></div>
        <div class="kv"><span>需核 F1</span><span>${fmt(g.reviewF1, 2)}</span></div>
        <div class="kv"><span>最低识别分</span><span>${fmt(g.minRecognition, 3)}</span></div>
        <div class="kv"><span>逐字准确率</span><span>${pct(g.glyphAccuracy)}</span></div>
      </div>`;
    })
    .join("");
}

/* ---------- panel 5: speed ---------- */

async function runBench() {
  const cores = Number($("#core-select").value);
  $("#btn-bench").disabled = true;
  $("#speed-text").textContent = "运行中…";
  const r = await api("/api/bench", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ cores }) });
  const budget = 12000;
  const ratio = Math.min(1.4, r.elapsedMs / budget);
  const fill = $("#speed-fill");
  fill.style.width = `${Math.min(100, ratio * 100)}%`;
  fill.className = "speed-fill" + (r.withinBudget ? "" : " over");
  $("#speed-text").textContent =
    `${r.cores} 核 · ${r.rows} 行 · ${r.rounds} 轮 · 总计 ${fmt(r.elapsedMs, 0)}ms ` +
    `(训练 ${fmt(r.trainMs, 0)}ms + 验证 ${fmt(r.validateMs, 0)}ms) · 上限 ${budget}ms · ` +
    (r.withinBudget ? "达标 ✓" : "超时 ✗");
  $("#btn-bench").disabled = false;
}

/* ---------- wiring ---------- */

function bindSeg(sel, onClick) {
  const seg = $(sel);
  const buttons = seg.querySelectorAll("button");
  buttons.forEach((b) =>
    b.addEventListener("click", () => {
      buttons.forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      onClick(b.dataset.kind ?? b.dataset.line, b);
    }),
  );
  return buttons;
}

async function init() {
  state.overview = await api("/api/overview");
  $("#chip-rows").textContent = `${state.overview.rows} 行`;
  $("#chip-pairs").textContent = `${state.overview.pairs} 组配对`;
  $("#chip-tol").textContent = `容差 < ${state.overview.tolerance}`;
  $("#chip-budget").textContent = `${state.overview.speedBudgetMs / 1000}s / 4 核`;

  // initial layout display
  const lay = await api(`/api/layout?kind=${state.layout}`);
  renderLayout(lay);

  bindSeg("#layout-seg", async (kind) => {
    state.layout = kind;
    renderLayout(await api(`/api/layout?kind=${kind}`));
    $("#pred-cols").innerHTML = "";
  });

  $("#btn-train").addEventListener("click", async () => {
    $("#btn-train").disabled = true;
    $("#btn-train").textContent = "训练中…";
    const cmp = await api("/api/compare", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ layout: state.layout }) });
    renderCompare(cmp);
    await renderPredictions();
    $("#btn-train").disabled = false;
    $("#btn-train").textContent = "开始训练 (4 轮)";
  });

  // reprint fixed lines selector: which two to correct
  const fixSeg = $("#fix-seg");
  const pairs = [
    [1, 4],
    [0, 5],
    [2, 6],
    [3, 7],
  ];
  fixSeg.innerHTML = pairs.map((p, i) => `<button data-kind="${i}" class="${i === 0 ? "active" : ""}">更正 L${p[0] + 1} + L${p[1] + 1}</button>`).join("");
  bindSeg("#fix-seg", (_k, btn) => {
    const idx = Number(btn.dataset.kind);
    state.fixedLines = pairs[idx];
    runReprint();
  });
  $("#btn-reprint").addEventListener("click", runReprint);
  $("#chk-nomask").addEventListener("change", runReprint);

  // grades
  renderGrades(await api("/api/validate"));

  $("#btn-bench").addEventListener("click", runBench);

  // auto-run the reprint panel once so it is populated
  await runReprint();
}

init().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML("beforeend", `<div style="color:#ff6b6b;padding:20px;font-family:monospace">加载失败: ${escapeHtml(err.message)}</div>`);
});
