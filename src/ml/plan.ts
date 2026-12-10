// Deterministic global batch plan. "同一个全局批次" is enforced literally:
// the seats and the centralized reference bake the SAME ordered list of global
// batches. Each round is a deterministic shuffle of all rows, chopped into
// full-size batches so one round is one complete pass over the data.
//
// 4 rounds (epochs) × ceil(n/BATCH_SIZE) steps: every row is consumed once per
// round, so the consumption ledger ("已消费样本") covers all rows and the
// reprint-retrain path can tell new lines from already-seen ones.

import { ROUNDS } from "../core/config.ts";
import { mulberry32, hashSeed, shuffled } from "../core/rng.ts";
import type { PreparedRow } from "../ml/model.ts";

export const BATCH_SIZE = 40;

export interface GlobalBatch {
  readonly round: number;
  readonly step: number;
  readonly rowIndexes: readonly number[];
}

export function buildGlobalBatches(
  n: number,
  seed = 20260101,
): GlobalBatch[] {
  const plan: GlobalBatch[] = [];
  const steps = Math.ceil(n / BATCH_SIZE);
  for (let round = 0; round < ROUNDS; round++) {
    const rng = mulberry32(hashSeed("batchplan", seed, round));
    const order = shuffled([...Array(n).keys()], rng);
    for (let step = 0; step < steps; step++) {
      const start = step * BATCH_SIZE;
      // The last batch may be short when n is not a multiple of BATCH_SIZE.
      const idx: number[] = [];
      for (let k = 0; k < BATCH_SIZE && start + k < n; k++) idx.push(order[start + k]!);
      plan.push({ round, step, rowIndexes: idx });
    }
  }
  return plan;
}

/** How many times each row index is consumed across the whole plan. */
export function planLedger(plan: readonly GlobalBatch[], n: number): Int32Array {
  const counts = new Int32Array(n);
  for (const b of plan) for (const i of b.rowIndexes) counts[i]!++;
  return counts;
}

/** Balanced seat ownership: each row index -> seat in [0, seats). Round-robin
 *  over a deterministic shuffle gives every seat an equal share, and because
 *  ownership is a permutation the per-seat sums reconstitute the full batch. */
export function assignSeats(n: number, seats: number, seed = 20260101): Int32Array {
  const rng = mulberry32(hashSeed("seatfold", seed));
  const order = shuffled([...Array(n).keys()], rng);
  const out = new Int32Array(n);
  for (let k = 0; k < n; k++) out[order[k]!] = k % seats;
  return out;
}

/** The three seat layouts the UI can request, realized as ownership maps. */
export type LayoutKind = "pooled" | "sharded" | "skewed";

/**
 * - pooled:   ALL rows belong to seat 0 — one seat gets the whole faint set.
 * - sharded:  rows evenly split across all `seats` (parallel training).
 * - skewed:   seat 0 gets all grade>=2 (faintest) rows, the rest are spread
 *             over seats 1..; used to demonstrate an unbalanced distribution.
 */
export function layoutOwnership(
  rows: readonly PreparedRow[],
  seats: number,
  kind: LayoutKind,
  seed = 20260101,
): Int32Array {
  const n = rows.length;
  const own = new Int32Array(n).fill(-1);
  if (kind === "pooled") {
    own.fill(0);
    return own;
  }
  if (kind === "sharded") {
    return assignSeats(n, seats, seed);
  }
  // skewed: all faint (grade>=2) to seat 0, the rest evenly across the others.
  let restSeat = 1;
  const rest = [] as number[];
  for (let i = 0; i < n; i++) {
    if (rows[i]!.grade >= 2) own[i] = 0;
    else rest.push(i);
  }
  const rng = mulberry32(hashSeed("skew", seed));
  const order = shuffled(rest, rng);
  for (let k = 0; k < order.length; k++) {
    own[order[k]!] = 1 + (k % Math.max(1, seats - 1));
  }
  void restSeat;
  return own;
}
