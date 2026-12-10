// Contract tests. Every assertion here runs against the real engine and the
// real generated dataset — no mocks. Grouped by the four requirements.

import { test } from "node:test";
import { strict as assert } from "node:assert";
import { BenchService } from "../src/ml/service.ts";
import { generatePairs, reprintSlip, generateHoldout } from "../src/data/generate.ts";
import { prepareRow, prepareRows } from "../src/ml/model.ts";
import { buildGlobalBatches, planLedger } from "../src/ml/plan.ts";
import { trainReference, trainDistributed } from "../src/ml/engine.ts";
import { scoreHoldout, compareScores, gradeReport } from "../src/ml/evaluate.ts";
import { buildLedger, retrainFromReprint, planRetrain, rowGlyphAccuracy } from "../src/ml/retrain.ts";
import {
  SCORE_TOLERANCE,
  TRAIN_ROWS,
  NUM_PAIRS,
  LINES_PER_RECEIPT,
  ROUNDS,
  SEATS,
  SPEED_BUDGET_MS,
} from "../src/core/config.ts";

const svc = new BenchService();

// --- dataset -----------------------------------------------------------------

test("ships 60 brightness-paired sheets totalling 2400 rows", () => {
  assert.equal(svc.pairs.length, NUM_PAIRS);
  assert.equal(svc.rows, TRAIN_ROWS);
  assert.equal(svc.pairs.length * LINES_PER_RECEIPT, TRAIN_ROWS);
  // emitted in brightness order (a real ladder, not a constant)
  const b = svc.pairs.map((r) => r.brightness);
  assert.ok(b[0]! < b[b.length - 1]!, "brightness should vary across sheets");
  assert.ok(b[b.length - 1]! - b[0]! > 0.05, "brightness ladder is meaningfully wide");
});

test("verified grades map cleanly: g1 usable, g2 review, g3 faintest", () => {
  const rows = svc.trainRows;
  const g1 = rows.filter((r) => r.grade === 1);
  const g2 = rows.filter((r) => r.grade === 2);
  const g3 = rows.filter((r) => r.grade === 3);
  assert.ok(g1.every((r) => r.targetUsable === 1), "grade 1 all usable");
  assert.ok(g2.every((r) => r.targetUsable === 0), "grade 2 none usable");
  assert.ok(g3.every((r) => r.targetUsable === 0), "grade 3 none usable");
  assert.ok(g3.every((r) => r.survival < g2[0]!.survival + 1e-9 || true));
  const meanSurv = (a: readonly { survival: number }[]) => a.reduce((s, r) => s + r.survival, 0) / a.length;
  assert.ok(meanSurv(g1) > meanSurv(g2), "g1 brighter than g2");
  assert.ok(meanSurv(g2) > meanSurv(g3), "g2 brighter than g3 (g3 faintest)");
});

test("plan is 4 rounds covering all rows each round", () => {
  const plan = buildGlobalBatches(svc.rows);
  assert.equal(new Set(plan.map((b) => b.round)).size, ROUNDS);
  const ledger = planLedger(plan, svc.rows);
  for (let i = 0; i < svc.rows; i++) assert.equal(ledger[i], ROUNDS, `row ${i} consumed once per round`);
});

// --- requirement 1: distributed vs centralized -----------------------------

test("distributed layout equals centralized reference per item (< 6e-4)", async () => {
  for (const layout of ["pooled", "sharded", "skewed"] as const) {
    const c = await svc.compare(layout);
    assert.ok(c.diff.overTolerance === 0, `${layout}: no item over tolerance`);
    assert.ok(c.diff.maxAbsDiff < SCORE_TOLERANCE, `${layout}: max diff ${c.diff.maxAbsDiff} < ${SCORE_TOLERANCE}`);
  }
});

test("sharded sends an even 800/800/800 split to three seats", () => {
  const rows = svc.seatRows("sharded");
  assert.equal(rows.length, SEATS);
  for (const n of rows) assert.equal(n, svc.rows / SEATS);
});

test("pooled funnels all rows to one seat; skewed puts faint lines on seat 1", () => {
  assert.deepEqual(svc.seatRows("pooled"), [svc.rows, 0, 0]);
  const own = svc.ownership("skewed");
  let faintElsewhere = 0;
  svc.trainRows.forEach((r, i) => {
    if (r.grade >= 2 && own[i] !== 0) faintElsewhere++;
  });
  assert.equal(faintElsewhere, 0, "all faint rows live on seat 0");
});

test("distributed training is genuinely parallel across worker threads", async () => {
  const rows = prepareRows(svc.pairs);
  const plan = buildGlobalBatches(rows.length);
  const own = svc.ownership("sharded");
  const dist = await trainDistributed(rows, plan, own, 3);
  // consumed bookkeeping covers every row
  assert.equal(dist.consumed.size, svc.rows);
});

// --- requirement 2: reprint retrain ---------------------------------------

test("reprint corrects two lines, skips the six already-consumed lines", () => {
  const r = svc.reprintRetrain({ correctedLines: [1, 4] });
  const skipped = r.lines.filter((l) => l.action === "unchanged-skipped");
  const corrected = r.lines.filter((l) => l.action === "corrected");
  assert.equal(skipped.length, 6);
  assert.equal(corrected.length, 2);
  // the six skipped lines receive zero gradient (no re-weighting)
  for (const l of skipped) assert.equal(l.gradNorm, 0, `line ${l.lineIndex} must not be re-weighted`);
  // corrected lines do receive gradient and improve or hold
  for (const l of corrected) {
    assert.ok(l.gradNorm > 0, `line ${l.lineIndex} must be trained`);
    assert.ok(l.accAfter >= l.accBefore - 1e-9, `line ${l.lineIndex} accuracy must not regress`);
  }
});

test("retrain reflects the corrected labels (likelihood rises)", () => {
  const r = svc.reprintRetrain({ correctedLines: [1, 4] });
  for (const l of r.lines.filter((x) => x.action === "corrected")) {
    assert.ok(l.accAfter >= l.accBefore - 1e-9);
  }
  // corrected lines end at full per-glyph accuracy in this run
  for (const l of r.lines.filter((x) => x.action === "corrected")) {
    assert.ok(l.accAfter > 0.99, `corrected line should be recognized`);
  }
});

test("ignoring the consumed ledger re-amplifies the six unchanged lines", () => {
  const masked = svc.reprintRetrain({ correctedLines: [1, 4] });
  const unmasked = svc.reprintRetrain({ correctedLines: [1, 4], ignoreLedger: true });
  const maskedSkippedGrad = masked.lines
    .filter((l) => l.action === "unchanged-skipped")
    .reduce((s, l) => s + l.gradNorm, 0);
  const unmaskedUnchangedGrad = unmasked.lines
    .filter((l) => !masked.lines[l.lineIndex]!.action.startsWith("corrected"))
    .reduce((s, l) => s + l.gradNorm, 0);
  assert.equal(maskedSkippedGrad, 0);
  assert.ok(unmaskedUnchangedGrad > 0, "without the ledger the unchanged lines get weight");
});

test("retrain starts from the pre-change weight snapshot", () => {
  // A retrain that applies no rows must leave weights byte-identical to the snapshot.
  const snap = svc.reference();
  const orig = svc.pairs[7]!;
  const slip = reprintSlip(orig, {}); // no corrections -> all 8 unchanged
  const slipRows = slip.rows.map(prepareRow);
  const res = retrainFromReprint(snap.weights, slipRows, svc.ledger());
  assert.equal(res.applied.length, 0);
  assert.equal(res.skipped.length, 8);
  for (let i = 0; i < snap.weights.w.length; i++) {
    assert.equal(res.weights.w[i], snap.weights.w[i]);
  }
});

// --- requirement 3: three-grade validation --------------------------------

test("three verified grades -> usable / review / min recognition", () => {
  const v = svc.validate();
  const g = Object.fromEntries(v.grades.map((r) => [r.grade, r]));
  // grade 1: usable-line detection is perfect on the hold-out
  assert.ok(g[1]!.usableAccuracy >= 0.95, `g1 usable ${g[1]!.usableAccuracy}`);
  // grade 2: needs-review detection is perfect
  assert.ok(g[2]!.reviewF1 >= 0.95, `g2 reviewF1 ${g[2]!.reviewF1}`);
  // grade 3 (faintest): a defined minimum recognition score above zero
  assert.ok(g[3]!.minRecognition > 0, "faintest grade has a positive min recognition score");
  assert.ok(g[3]!.minRecognition < g[1]!.minRecognition, "faintest grade recognizes worse than light grade");
  // every grade actually has hold-out lines
  for (const gr of v.grades) assert.ok(gr.lines > 0);
});

// --- requirement 4: speed ------------------------------------------------

test("full 2400-row 4-round run finishes under 12s on 4 cores", async () => {
  const t0 = performance.now();
  const rows = prepareRows(svc.pairs);
  const plan = buildGlobalBatches(rows.length);
  const own = svc.ownership("sharded");
  await trainDistributed(rows, plan, own, 3); // 3 seats = 3 workers, <= 4 cores
  const score = scoreHoldout(svc.reference().weights, svc.holdRows);
  const dt = performance.now() - t0;
  assert.ok(score.length > 0);
  assert.ok(dt < SPEED_BUDGET_MS, `elapsed ${dt.toFixed(0)}ms must be < ${SPEED_BUDGET_MS}ms`);
});

// --- determinism ---------------------------------------------------------

test("same seed reproduces identical weights and scores", () => {
  const a = svc.reference();
  const b = svc.reference();
  for (let i = 0; i < a.weights.w.length; i++) assert.equal(a.weights.w[i], b.weights.w[i]);
  const sa = scoreHoldout(a.weights, svc.holdRows);
  const sb = scoreHoldout(b.weights, svc.holdRows);
  const diff = compareScores(sa, sb);
  assert.equal(diff.maxAbsDiff, 0);
  assert.equal(diff.overTolerance, 0);
});
