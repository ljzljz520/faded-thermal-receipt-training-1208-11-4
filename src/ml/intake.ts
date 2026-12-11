// Re-scan intake ("补扫受理窗口").
//
// An archivist submits re-shot, human-confirmed character lines. Those lines are
// calibration samples: they drive an IN-PLACE incremental update of the live
// recognizer, and the updated model is immediately run over the whole existing
// ticket pool. Every pool row whose score is still below the recognition
// threshold becomes a re-scan box in a new work order.
//
// Two-step incremental update. The confirmed rows are ordered by ink survival;
// all but the faintest are step 0, and the single faintest row is left alone in
// the step-1 tail batch, so the update is exercised on a one-row tail exactly
// as the contract asks. The centralized and 2-seat distributed paths consume
// the SAME plan from the SAME snapshot, so the hold-out posteriors agree and the
// dispatched boxes are identical.

import {
  INCREMENTAL_SCORE_TOLERANCE,
  INTAKE_SEATS,
  RECOGNITION_THRESHOLD,
} from "../core/config.ts";
import { prepareRow, rowScore, type PreparedRow, type WeightArrays } from "./model.ts";
import { trainDistributed, trainReference } from "./engine.ts";
import { assignSeats, type GlobalBatch } from "./plan.ts";
import { compareScores, scoreHoldout, type DiffReport, type ItemScore } from "./evaluate.ts";

/** A command-line row box flagged for re-scan. */
export interface RescanBox {
  readonly receiptId: number;
  readonly lineIndex: number;
  readonly score: number;
  readonly grade: number;
  readonly text: string;
}

/** One work order: the boxes of a single receipt that must be re-scanned. */
export interface WorkOrder {
  readonly receiptId: number;
  readonly boxes: RescanBox[];
}

export function workOrderKeys(orders: readonly WorkOrder[]): string[] {
  const keys: string[] = [];
  for (const o of orders) for (const b of o.boxes) keys.push(`${b.receiptId}:${b.lineIndex}`);
  keys.sort();
  return keys;
}

/** Every pool row below the threshold, grouped into per-receipt work orders. */
export function dispatchWorkOrders(
  W: WeightArrays,
  poolRows: readonly PreparedRow[],
  threshold = RECOGNITION_THRESHOLD,
): WorkOrder[] {
  const byReceipt = new Map<number, RescanBox[]>();
  for (const row of poolRows) {
    const s = rowScore(W, row);
    if (s >= threshold) continue;
    const list = byReceipt.get(row.receiptId) ?? [];
    list.push({
      receiptId: row.receiptId,
      lineIndex: row.lineIndex,
      score: s,
      grade: row.grade,
      text: row.text,
    });
    byReceipt.set(row.receiptId, list);
  }
  const orders: WorkOrder[] = [];
  for (const [receiptId, boxes] of [...byReceipt.entries()].sort((a, b) => a[0] - b[0])) {
    boxes.sort((a, b) => a.lineIndex - b.lineIndex);
    orders.push({ receiptId, boxes });
  }
  return orders;
}

/**
 * Two-step plan. Rows are ordered darkest-survival-first; the single faintest
 * row is deliberately isolated as the last, one-row batch (尾批只剩一行).
 * Row indexes refer to positions in `rows`.
 */
export function buildIncrementalPlan(
  rows: readonly PreparedRow[],
  tailSize = 1,
): GlobalBatch[] {
  const order = rows
    .map((r, i) => ({ i, survival: r.survival }))
    .sort((a, b) => a.survival - b.survival || a.i - b.i);
  const tail = order.slice(0, Math.max(1, Math.min(tailSize, rows.length))).map((o) => o.i);
  const head = order.slice(tail.length).map((o) => o.i);
  const plan: GlobalBatch[] = [];
  if (head.length) plan.push({ round: 0, step: 0, rowIndexes: head });
  plan.push({ round: 0, step: plan.length, rowIndexes: tail });
  return plan;
}

export interface IncrementalSide {
  readonly weights: WeightArrays;
  readonly elapsedMs: number;
  readonly dispatched: WorkOrder[];
  readonly dispatchedTotal: number;
  readonly scores: readonly ItemScore[];
}

export interface IncrementalReport {
  readonly steps: number;
  readonly rows: number;
  readonly tailSize: number;
  readonly tailSurvival: number;
  readonly centralized: IncrementalSide;
  readonly distributed: IncrementalSide;
  readonly diff: DiffReport;
  readonly tolerance: number;
  readonly withinTolerance: boolean;
  readonly dispatchedMatch: boolean;
  readonly centralizedDispatched: number;
  readonly distributedDispatched: number;
}

export interface IncrementalOptions {
  readonly seed?: number;
  readonly seats?: number;
  readonly tailSize?: number;
  readonly tolerance?: number;
  readonly threshold?: number;
}

/**
 * Run the same confirmed rows through both incremental paths from `snapshot`,
 * compare hold-out posteriors, and compare the dispatched re-scan boxes.
 */
export async function runIncrementalComparison(
  snapshot: WeightArrays,
  calibrationRows: readonly PreparedRow[],
  poolRows: readonly PreparedRow[],
  holdRows: readonly PreparedRow[],
  opts: IncrementalOptions = {},
): Promise<IncrementalReport> {
  const seed = opts.seed ?? 1234;
  const seats = opts.seats ?? INTAKE_SEATS;
  const threshold = opts.threshold ?? RECOGNITION_THRESHOLD;
  const tolerance = opts.tolerance ?? INCREMENTAL_SCORE_TOLERANCE;
  const plan = buildIncrementalPlan(calibrationRows, opts.tailSize ?? 1);
  const tail = plan[plan.length - 1]!.rowIndexes;
  const tailSurvival = Math.min(...tail.map((i) => calibrationRows[i]!.survival));

  const c = trainReference(calibrationRows, plan, seed, snapshot);
  const ownership = assignSeats(calibrationRows.length, seats, seed);
  const d = await trainDistributed(calibrationRows, plan, ownership, seats, seed, snapshot);

  const sRef = scoreHoldout(c.weights, holdRows);
  const sDist = scoreHoldout(d.weights, holdRows);
  const diff = compareScores(sDist, sRef, tolerance);

  const dispC = dispatchWorkOrders(c.weights, poolRows, threshold);
  const dispD = dispatchWorkOrders(d.weights, poolRows, threshold);
  const kc = workOrderKeys(dispC);
  const kd = workOrderKeys(dispD);
  const dispatchedMatch =
    kc.length === kd.length && kc.every((k, i) => k === kd[i]);

  return {
    steps: plan.length,
    rows: calibrationRows.length,
    tailSize: tail.length,
    tailSurvival,
    centralized: {
      weights: c.weights,
      elapsedMs: c.elapsedMs,
      dispatched: dispC,
      dispatchedTotal: kc.length,
      scores: sRef,
    },
    distributed: {
      weights: d.weights,
      elapsedMs: d.elapsedMs,
      dispatched: dispD,
      dispatchedTotal: kd.length,
      scores: sDist,
    },
    diff,
    tolerance,
    withinTolerance: diff.overTolerance === 0 && diff.maxAbsDiff <= tolerance,
    dispatchedMatch,
    centralizedDispatched: kc.length,
    distributedDispatched: kd.length,
  };
}

// --- live coalescing window -------------------------------------------------

export interface IntakeResult {
  /** Monotonic model version after this batch was applied. */
  readonly version: number;
  readonly submittedImages: number;
  readonly submittedRows: number;
  readonly steps: number;
  readonly tailSize: number;
  readonly dispatched: number;
  readonly dispatchedDelta: number;
  readonly updateMs: number;
  readonly elapsedMs: number;
  readonly workOrders: WorkOrder[];
}

interface Pending {
  readonly rows: PreparedRow[];
  readonly images: number;
  readonly resolve: (r: IntakeResult) => void;
  readonly reject: (e: unknown) => void;
}

/**
 * Coalescing intake. Submissions that land together in one short window are
 * merged into a single incremental update, so a burst of e.g. 200 simultaneous
 * re-shots is one update rather than 200 sequential ones. Every caller in the
 * merged burst resolves with the same version's work-order dispatch.
 */
export class CoalescingIntake {
  private pending: Pending[] = [];
  private draining = false;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private version = 0;
  private lastDispatch = 0;
  private readonly update: (rows: PreparedRow[], images: number) => Promise<{
    steps: number;
    tailSize: number;
    updateMs: number;
    dispatched: number;
    workOrders: WorkOrder[];
  }>;
  private readonly coalesceMs: number;

  constructor(
    update: (rows: PreparedRow[], images: number) => Promise<{
      steps: number;
      tailSize: number;
      updateMs: number;
      dispatched: number;
      workOrders: WorkOrder[];
    }>,
    coalesceMs: number,
  ) {
    this.update = update;
    this.coalesceMs = coalesceMs;
  }

  get currentVersion(): number {
    return this.version;
  }

  get lastDispatched(): number {
    return this.lastDispatch;
  }

  /** Seed the dispatch baseline (e.g. the snapshot's dispatch) so the first
   *  update reports a real delta rather than the whole pool. */
  setDispatchBaseline(count: number): void {
    this.lastDispatch = count;
  }

  submit(rows: readonly PreparedRow[], images = 1): Promise<IntakeResult> {
    return new Promise<IntakeResult>((resolve, reject) => {
      this.pending.push({ rows: [...rows], images, resolve, reject });
      this.schedule();
    });
  }

  private schedule(): void {
    if (this.timer || this.draining) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      void this.drain();
    }, this.coalesceMs);
  }

  private async drain(): Promise<void> {
    if (this.draining) return;
    const burst = this.pending.splice(0);
    if (burst.length === 0) return;
    this.draining = true;
    const t0 = performance.now();
    try {
      const rows: PreparedRow[] = [];
      let images = 0;
      for (const p of burst) {
        rows.push(...p.rows);
        images += p.images;
      }
      const out = await this.update(rows, images);
      this.version += 1;
      const delta = out.dispatched - this.lastDispatch;
      this.lastDispatch = out.dispatched;
      const result: IntakeResult = {
        version: this.version,
        submittedImages: images,
        submittedRows: rows.length,
        steps: out.steps,
        tailSize: out.tailSize,
        dispatched: out.dispatched,
        dispatchedDelta: delta,
        updateMs: out.updateMs,
        elapsedMs: performance.now() - t0,
        workOrders: out.workOrders,
      };
      for (const p of burst) p.resolve(result);
    } catch (err) {
      for (const p of burst) p.reject(err);
    } finally {
      this.draining = false;
      if (this.pending.length) this.schedule();
    }
  }
}
