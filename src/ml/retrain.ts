// Reprint ("复照") retraining.
//
// Scenario: a clean reprint of an already-seen order is produced (same order
// number), but an annotator corrects only TWO of its eight lines. Retraining
// must (a) reflect the corrected labels, and (b) NOT re-amplify the other six
// unchanged lines, which were already consumed during the original run.
//
// Mechanism: retrain starts from the pre-change weight snapshot ("变更前权重
// 截面") and consults an already-consumed ledger ("已消费样本"), keyed by
// (receiptId, lineIndex) and carrying the consumed text. A slip row carries new
// information when:
//   - it is absent from the ledger        -> new line, apply
//   - present, but its text differs      -> annotation correction, apply
//   - present, text identical            -> already consumed, SKIP
//
// The skip is what prevents the six unchanged lines from being counted twice
// and having their feature weights inflated.

import type { PreparedRow, WeightArrays, GradientArrays } from "./model.ts";
import { applyUpdate, predictRow, rowGradient, zeroGrad } from "./model.ts";

export interface LedgerEntry {
  readonly count: number;
  readonly text: string;
}

export type ConsumptionLedger = Map<string, LedgerEntry>;

export function consumptionKey(receiptId: number, lineIndex: number): string {
  return `${receiptId}:${lineIndex}`;
}

/** Build a ledger from the rows a training run actually consumed. */
export function buildLedger(
  rows: readonly PreparedRow[],
  consumedCounts: Map<number, number>,
): ConsumptionLedger {
  const ledger: ConsumptionLedger = new Map();
  for (const [ri, count] of consumedCounts) {
    const row = rows[ri];
    if (!row) continue;
    const key = consumptionKey(row.receiptId, row.lineIndex);
    const prev = ledger.get(key);
    ledger.set(key, { count: (prev?.count ?? 0) + count, text: row.text });
  }
  return ledger;
}

export type RetrainAction = "new" | "corrected" | "unchanged-skipped";

export interface RetrainDecision {
  readonly row: PreparedRow;
  readonly key: string;
  readonly action: RetrainAction;
}

/** Decide, per slip row, whether it carries new information vs the ledger. */
export function planRetrain(
  slipRows: readonly PreparedRow[],
  ledger: ConsumptionLedger,
  ignoreLedger = false,
): RetrainDecision[] {
  return slipRows.map((row) => {
    const key = consumptionKey(row.receiptId, row.lineIndex);
    const prior = ledger.get(key);
    if (ignoreLedger || !prior) return { row, key, action: "new" as const };
    if (prior.text !== row.text) return { row, key, action: "corrected" as const };
    return { row, key, action: "unchanged-skipped" as const };
  });
}

export interface RetrainResult {
  readonly weights: WeightArrays;
  readonly decisions: RetrainDecision[];
  /** keys that received gradient updates */
  readonly applied: string[];
  /** keys deliberately skipped as already-consumed */
  readonly skipped: string[];
  /** key -> number of times it was applied during retrain */
  readonly appliedCounts: Map<string, number>;
  /** key -> summed per-row gradient L2 norm across epochs (re-weight evidence) */
  readonly gradNormByKey: Map<string, number>;
  readonly epochs: number;
}

export interface RetrainOptions {
  readonly epochs?: number;
  readonly lr?: number;
  /** Ignore the ledger mask (test-only): shows the mask is what suppresses
   *  re-amplification of the unchanged lines. */
  readonly ignoreLedger?: boolean;
}

function emptyGrad(W: WeightArrays): GradientArrays {
  return {
    w: new Float64Array(W.w.length),
    b: new Float64Array(W.b.length),
    u: new Float64Array(W.u.length),
    ub: new Float64Array(1),
  };
}

/** Per-row gradient into its own buffer; returns L2 norm. */
function isolatedGradNorm(W: WeightArrays, row: PreparedRow, tmp: GradientArrays): number {
  zeroGrad(tmp);
  rowGradient(W, row, 1, tmp);
  let s = 0;
  for (let i = 0; i < tmp.w.length; i++) s += tmp.w[i]! * tmp.w[i]!;
  for (let i = 0; i < tmp.b.length; i++) s += tmp.b[i]! * tmp.b[i]!;
  for (let i = 0; i < tmp.u.length; i++) s += tmp.u[i]! * tmp.u[i]!;
  s += tmp.ub[0]! * tmp.ub[0]!;
  return Math.sqrt(s);
}

/**
 * Retrain from `snapshot` over the informational slip rows, in place on a
 * CLONE of the snapshot (the snapshot is preserved for comparison). The skip
 * set receives zero gradient and is never counted, so unchanged lines cannot
 * inflate their weights.
 */
export function retrainFromReprint(
  snapshot: WeightArrays,
  slipRows: readonly PreparedRow[],
  ledger: ConsumptionLedger,
  opts: RetrainOptions = {},
): RetrainResult {
  const epochs = opts.epochs ?? 8;
  const lr = opts.lr ?? 0.3;
  const W: WeightArrays = {
    w: new Float64Array(snapshot.w),
    b: new Float64Array(snapshot.b),
    u: new Float64Array(snapshot.u),
    ub: new Float64Array(snapshot.ub),
  };
  const decisions = planRetrain(slipRows, ledger, opts.ignoreLedger);
  const trainRows = decisions
    .filter((d) => d.action !== "unchanged-skipped")
    .map((d) => d.row);

  const appliedCounts = new Map<string, number>();
  const gradNormByKey = new Map<string, number>();
  const g = emptyGrad(W);
  const tmp = emptyGrad(W);

  // No informational rows -> no parameter step at all, so the snapshot is
  // returned byte-identical (weight decay alone must not perturb it).
  for (let e = 0; e < epochs && trainRows.length > 0; e++) {
    zeroGrad(g);
    for (const row of trainRows) {
      const key = consumptionKey(row.receiptId, row.lineIndex);
      const gn = isolatedGradNorm(W, row, tmp);
      rowGradient(W, row, 1, g);
      appliedCounts.set(key, (appliedCounts.get(key) ?? 0) + 1);
      gradNormByKey.set(key, (gradNormByKey.get(key) ?? 0) + gn);
    }
    applyUpdate(W, g, Math.max(1, trainRows.length), lr);
  }

  return {
    weights: W,
    decisions,
    applied: trainRows.map((r) => consumptionKey(r.receiptId, r.lineIndex)),
    skipped: decisions.filter((d) => d.action === "unchanged-skipped").map((d) => d.key),
    appliedCounts,
    gradNormByKey,
    epochs,
  };
}

/** Per-glyph top-1 accuracy of the model on a prepared row's gold text. */
export function rowGlyphAccuracy(W: WeightArrays, row: PreparedRow): number {
  const pr = predictRow(W, row);
  const pred = pr.text.split("");
  let hit = 0;
  for (let ci = 0; ci < row.labels.length; ci++) {
    if ((pred[ci] ?? "?") === (row.text[ci] ?? "?")) hit++;
  }
  return row.labels.length ? hit / row.labels.length : 0;
}
