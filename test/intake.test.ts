// Re-scan intake ("补扫受理窗口") contract tests. Everything runs against the
// real generator, the real model, and the real worker-thread engine.

import { test } from "node:test";
import { strict as assert } from "node:assert";
import { BenchService } from "../src/ml/service.ts";
import { prepareRow } from "../src/ml/model.ts";
import { rowScore } from "../src/ml/model.ts";
import { buildIncrementalPlan, dispatchWorkOrders, workOrderKeys } from "../src/ml/intake.ts";
import { generateIntakeWave } from "../src/data/generate.ts";
import {
  INCREMENTAL_SCORE_TOLERANCE,
  INTAKE_BUDGET_MS,
  INTAKE_SEATS,
  INTAKE_WAVE,
  NUM_CALIBRATION_SETS,
  RECOGNITION_THRESHOLD,
} from "../src/core/config.ts";

const svc = new BenchService();

// --- calibration material ----------------------------------------------------

test("ships 30 clarity-tagged calibration sets with one same-paper re-exposure", () => {
  const sets = svc.calibrationSets();
  assert.equal(sets.length, NUM_CALIBRATION_SETS);
  // every set carries a verified clarity/grade tag
  for (const s of sets) assert.ok([1, 2, 3].includes(s.grade));
  // exactly one second exposure of an already-photographed paper
  const second = sets.filter((s) => s.isSecondExposure);
  assert.equal(second.length, 1, "one 同纸两次曝光 pair");
  const exposed = second[0]!;
  const first = sets.find((s) => s.receiptId === exposed.receiptId && s.lineIndex === exposed.lineIndex && !s.isSecondExposure);
  assert.ok(first, "the second exposure shares the first paper's receipt+line");
  // exactly one deliberately faint set, and it is the faintest submitted row
  const faint = sets.filter((s) => s.isFaint);
  assert.equal(faint.length, 1);
  const rows = svc.calibrationRows();
  const faintest = rows.reduce((m, r) => (r.survival < m.survival ? r : m), rows[0]!);
  assert.equal(faintest.receiptId, faint[0]!.receiptId);
  assert.equal(faintest.lineIndex, faint[0]!.lineIndex);
});

// --- incremental plan --------------------------------------------------------

test("incremental plan is two steps with the faintest row alone in the tail", () => {
  const rows = svc.calibrationRows();
  const plan = buildIncrementalPlan(rows);
  assert.equal(plan.length, 2, "two update steps");
  const tail = plan[plan.length - 1]!;
  assert.equal(tail.rowIndexes.length, 1, "tail batch holds exactly one row");
  const head = plan[0]!;
  assert.equal(head.rowIndexes.length, rows.length - 1);
  // the tail row really is the faintest
  const tailSurvival = rows[tail.rowIndexes[0]!]!.survival;
  for (const r of rows) assert.ok(r.survival >= tailSurvival - 1e-12, "tail is the minimum-survival row");
});

// --- centralized vs 2-seat ---------------------------------------------------

test("incremental 2-step update: 2-seat matches centralized within 0.00025", async () => {
  const rep = await svc.incrementalCheck();
  assert.equal(rep.steps, 2);
  assert.equal(rep.tailSize, 1);
  assert.equal(rep.diff.items, svc.holdRows.length, "posterior scored on every held-out row");
  assert.ok(rep.diff.maxAbsDiff <= INCREMENTAL_SCORE_TOLERANCE,
    `max per-item gap ${rep.diff.maxAbsDiff} <= ${INCREMENTAL_SCORE_TOLERANCE}`);
  assert.equal(rep.diff.overTolerance, 0);
  assert.ok(rep.withinTolerance);
});

test("both incremental paths dispatch the exact same re-scan boxes", async () => {
  const rep = await svc.incrementalCheck();
  assert.ok(rep.dispatchedMatch, "dispatch sets identical");
  assert.equal(rep.centralizedDispatched, rep.distributedDispatched);
  // and every dispatched box is genuinely below the recognition threshold
  for (const order of rep.centralized.dispatched) {
    for (const box of order.boxes) assert.ok(box.score < RECOGNITION_THRESHOLD);
  }
  // work orders are per receipt and sorted
  const receipts = rep.centralized.dispatched.map((o) => o.receiptId);
  assert.deepEqual(receipts, [...receipts].sort((a, b) => a - b));
});

test("the update actually moves the model (not a no-op)", async () => {
  const rep = await svc.incrementalCheck();
  let moved = 0;
  let maxMove = 0;
  for (let i = 0; i < svc.poolRows.length; i++) {
    const d = Math.abs(
      rowScore(rep.centralized.weights, svc.poolRows[i]!) - rowScore(svc["weights"], svc.poolRows[i]!),
    );
    if (d > 1e-9) moved++;
    if (d > maxMove) maxMove = d;
  }
  assert.ok(moved > 0, "the increment changed posteriors");
  assert.ok(maxMove > 1e-4, `posteriors moved meaningfully (${maxMove})`);
});

test("incremental run is deterministic", async () => {
  const a = await svc.incrementalCheck();
  const b = await svc.incrementalCheck();
  assert.equal(a.diff.maxAbsDiff, b.diff.maxAbsDiff);
  assert.deepEqual(workOrderKeys(a.centralized.dispatched), workOrderKeys(b.centralized.dispatched));
});

// --- work order shape --------------------------------------------------------

test("dispatched work orders only contain sub-threshold boxes", () => {
  const orders = dispatchWorkOrders(svc["weights"], svc.poolRows, RECOGNITION_THRESHOLD);
  let boxes = 0;
  for (const o of orders) {
    assert.ok(o.boxes.length > 0, "no empty work order");
    for (const b of o.boxes) {
      boxes++;
      assert.ok(b.score < RECOGNITION_THRESHOLD);
      assert.equal(b.receiptId, o.receiptId);
    }
  }
  const keys = workOrderKeys(orders);
  assert.equal(new Set(keys).size, keys.length, "no duplicate boxes");
  assert.ok(boxes > 0, "some boxes are dispatched");
});

// --- concurrency stress ------------------------------------------------------

test("200 re-shot images in one wave produce a visible dispatch under 1s", async () => {
  const fresh = new BenchService();
  const rep = await fresh.throughputWave(INTAKE_WAVE);
  assert.equal(rep.images, INTAKE_WAVE);
  assert.equal(rep.batches, INTAKE_WAVE, "200 separate submissions");
  assert.ok(rep.elapsedMs < INTAKE_BUDGET_MS, `wave ${rep.elapsedMs.toFixed(0)}ms < ${INTAKE_BUDGET_MS}ms`);
  assert.ok(rep.withinBudget);
  assert.equal(rep.version, 1, "one coalesced update, not 200");
  // the dispatch the page renders exists and is real
  assert.ok(rep.dispatched > 0);
  assert.ok(rep.workOrders > 0);
});

test("a burst is coalesced into a single version but every caller resolves", async () => {
  const fresh = new BenchService();
  const wave = generateIntakeWave(50);
  const results = await fresh.submitIntake(wave.map((b) => ({ rows: b.rows.map(prepareRow) })));
  assert.equal(results.length, 50);
  const versions = new Set(results.map((r) => r.version));
  assert.equal(versions.size, 1, "all callers see one version");
  for (const r of results) assert.equal(r.submittedRows, 50 * (wave[0]!.rows.length));
});

test("a second wave increments the version and re-dispatches", async () => {
  const fresh = new BenchService();
  await fresh.throughputWave(20);
  const second = await fresh.throughputWave(20);
  assert.equal(second.version, 2, "second wave is a new model version");
  assert.ok(second.dispatched > 0);
});

// --- live submit path (what the page calls) ---------------------------------

test("submitting calibration sets applies one live update and re-dispatches", async () => {
  const fresh = new BenchService();
  const before = fresh.currentDispatch();
  const beforeCount = before.reduce((n, o) => n + o.boxes.length, 0);
  const res = await fresh.submitCalibrationSets(fresh.calibrationSets().map((s) => s.setIndex));
  assert.equal(res.length, fresh.calibrationSets().length);
  const last = res[res.length - 1]!;
  assert.equal(last.version, 1);
  assert.equal(last.steps, 2);
  assert.equal(last.tailSize, 1);
  assert.equal(last.submittedRows, fresh.calibrationSets().length);
  // the live dispatch after the update is well-formed
  const after = fresh.currentDispatch();
  const afterCount = after.reduce((n, o) => n + o.boxes.length, 0);
  assert.equal(last.dispatched, afterCount);
  assert.ok(afterCount > 0);
  // the first update reports a real (not whole-pool) delta
  assert.equal(last.dispatchedDelta, afterCount - beforeCount);
});
