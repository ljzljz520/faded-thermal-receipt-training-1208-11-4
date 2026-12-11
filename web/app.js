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

/* ---------- panel 6: re-scan intake ---------- */

const intakeState = { selected: new Set() };

async function loadIntake() {
  const data = await api("/api/intake");
  const grid = $("#calib-grid");
  grid.innerHTML = data.sets
    .map((s) => {
      intakeState.selected.add(s.setIndex);
      const tags = [];
      if (s.isSecondExposure) tags.push(`<span class="calib-tag reexp">对照件</span>`);
      if (s.isFaint) tags.push(`<span class="calib-tag faint">极淡</span>`);
      return `
      <label class="calib-set">
        <input type="checkbox" data-set="${s.setIndex}" checked />
        <span class="calib-body">
          <span class="calib-line">
            <span class="badge g${s.grade}">清晰度 ${s.grade}</span>
            <span class="calib-txt">${escapeHtml(s.text)}</span>
          </span>
          <span class="calib-meta">票 ${s.receiptId} · L${s.lineIndex + 1} ${tags.join("")}</span>
        </span>
      </label>`;
    })
    .join("");
  grid.querySelectorAll("input[type=checkbox]").forEach((el) => {
    el.addEventListener("change", () => {
      const idx = Number(el.dataset.set);
      if (el.checked) intakeState.selected.add(idx);
      else intakeState.selected.delete(idx);
    });
  });
  $("#calib-count").textContent = String(data.sets.length);
  $("#dispatch-note").textContent = `识读门槛：行得分 < ${data.threshold} 判为需重拍`;
  $("#intake-version").textContent = String(data.state.version);
  await refreshDispatch();
}

async function refreshDispatch() {
  const d = await api("/api/dispatch");
  $("#intake-version").textContent = String(d.state.version);
  $("#dispatch-count").textContent = String(d.count);
  renderDispatch(d.workOrders);
}

function renderDispatch(orders) {
  const grid = $("#dispatch-grid");
  if (!orders.length) {
    grid.innerHTML = `<div class="dispatch-empty">当前没有低于识读门槛的行框。</div>`;
    return;
  }
  grid.innerHTML = orders
    .slice(0, 24)
    .map(
      (o) => `
      <div class="dispatch-order">
        <div class="do-head">票 ${o.receiptId} <span>${o.boxes.length} 个行框</span></div>
        <div class="do-boxes">
          ${o.boxes
            .map(
              (b) => `
            <div class="do-box">
              <span class="ln">L${b.lineIndex + 1}</span>
              <span class="badge g${b.grade}">淡${b.grade}</span>
              <span class="score">${fmt(b.score, 3)}</span>
            </div>`,
            )
            .join("")}
        </div>
      </div>`,
    )
    .join("");
}

async function submitIntake() {
  const btn = $("#btn-intake-submit");
  btn.disabled = true;
  const t0 = performance.now();
  const sets = [...intakeState.selected].sort((a, b) => a - b);
  const r = await api("/api/intake/submit", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ sets }),
  });
  const wall = performance.now() - t0;
  $("#intake-version").textContent = String(r.version);
  $("#intake-result").innerHTML =
    `<span class="ok-line">已就地更新 · 提交 <b>${r.submittedRows}</b> 行 / ${r.submittedImages} 套` +
    ` · ${r.steps} 步（尾批 ${r.tailSize} 行）· 更新 ${fmt(r.updateMs, 0)}ms · 端到端 ${fmt(wall, 0)}ms` +
    ` · 本轮派发行框变化 <b>${r.dispatchedDelta >= 0 ? "+" : ""}${r.dispatchedDelta}</b></span>`;
  renderDispatch(r.workOrders.slice(0, 24));
  $("#dispatch-count").textContent = String(r.dispatched);
  btn.disabled = false;
}

async function compareIntake() {
  const btn = $("#btn-intake-compare");
  btn.disabled = true;
  const r = await api("/api/intake/compare", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({}),
  });
  $("#inc-steps").textContent = `${r.steps} 步 / ${r.tailSize} 行`;
  $("#inc-diff").textContent = sci(r.diff.maxAbsDiff);
  $("#inc-dispatch").textContent = `${r.centralizedDispatched} / ${r.distributedDispatched}`;
  $("#inc-match").textContent = r.dispatchedMatch ? "完全吻合 ✓" : "不一致 ✗";
  const v = $("#inc-verdict");
  const pass = r.withinTolerance && r.dispatchedMatch;
  v.textContent = pass ? `差 ≤ ${r.tolerance} ✓` : "超差 ✗";
  v.className = "verdict " + (pass ? "pass" : "fail");
  $("#intake-result").innerHTML =
    `<span class="ok-line">两步增量：集中 ${fmt(r.centralizedMs, 0)}ms · 两席 ${fmt(r.distributedMs, 0)}ms` +
    ` · 尾批仅含最淡一行（生存率 ${fmt(r.tailSurvival, 3)}）· ${r.diff.items} 条留出后验逐项对比</span>`;
  renderDispatch(r.workOrders);
  btn.disabled = false;
}

async function runIntakeWave() {
  const btn = $("#btn-intake-wave");
  btn.disabled = true;
  $("#intake-result").innerHTML = `<span class="ok-line">200 份补拍涌入中…</span>`;
  const r = await api("/api/intake/wave", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ count: 200 }),
  });
  $("#intake-version").textContent = String(r.version);
  $("#dispatch-count").textContent = String(r.dispatched);
  $("#intake-result").innerHTML =
    `<span class="${r.withinBudget ? "ok-line" : "bad-line"}">${r.images} 份补拍 / ${r.batches} 次提交 合并为 1 次更新` +
    ` · 端到端 <b>${fmt(r.elapsedMs, 0)}ms</b>（上限 1000ms）· ${r.withinBudget ? "页面可见 ✓" : "超时 ✗"}` +
    ` · 派工单 ${r.dispatched} 个行框</span>`;
  await refreshDispatch();
  btn.disabled = false;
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

  // intake
  $("#btn-intake-submit").addEventListener("click", () => submitIntake().catch(showError));
  $("#btn-intake-compare").addEventListener("click", () => compareIntake().catch(showError));
  $("#btn-intake-wave").addEventListener("click", () => runIntakeWave().catch(showError));

  // auto-run the reprint panel once so it is populated
  await runReprint();

  // calibration window: list sets + show the current dispatch
  await loadIntake();
}

function showError(err) {
  console.error(err);
  $("#intake-result").innerHTML = `<span class="bad-line">${escapeHtml(err.message)}</span>`;
}

init().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML("beforeend", `<div style="color:#ff6b6b;padding:20px;font-family:monospace">加载失败: ${escapeHtml(err.message)}</div>`);
});
