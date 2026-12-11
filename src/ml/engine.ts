// Training engine: one centralized reference and a genuine multi-seat
// data-parallel path, both consuming the SAME global batch plan from the SAME
// initial weights.
//
// The centralized reference iterates the plan on one thread: accumulate a
// global batch sequentially, apply one update. The distributed path runs `seats`
// persistent Worker threads; each accumulates its owned share of each global
// batch and the coordinator sums the partials before applying the same update.
// Ownership is a partition and per-row gradients depend only on (row, weights),
// so the two sums are equal up to float association (~1e-13), which is why the
// per-item scores agree far inside the 6e-4 contract.

import { Worker } from "node:worker_threads";
import { fileURLToPath } from "node:url";
import os from "node:os";
import {
  GRAD_LEN,
  type PreparedRow,
  type WeightArrays,
  applyUpdate,
  makeWeights,
  rowGradient,
  weightsFromFlat,
  zeroGrad,
} from "../ml/model.ts";
import type { GlobalBatch } from "../ml/plan.ts";
import { BATCH_SIZE } from "../ml/plan.ts";
import { FEATURES, NUM_CLASSES_EXPORT as C } from "../core/config.ts";

const SEAT_URL = fileURLToPath(new URL("../parallel/seatWorker.ts", import.meta.url));

export interface TrainResult {
  readonly weights: WeightArrays;
  readonly consumed: Map<number, number>; // row index -> consumptions
  readonly elapsedMs: number;
  /** total weighted loss per seat over the whole run (reporting only) */
  readonly seatLoss: number[];
}

export function flattenWeights(W: WeightArrays): Float64Array {
  const flat = new Float64Array(GRAD_LEN);
  flat.set(W.w, 0);
  flat.set(W.b, W.w.length);
  flat.set(W.u, W.w.length + C);
  flat.set(W.ub, W.w.length + C + FEATURES);
  return flat;
}

export function unflattenWeights(flat: Float64Array): WeightArrays {
  return weightsFromFlat(flat.slice());
}

/** Independent copy of a weight bundle, so a starting snapshot can be handed to
 *  both the centralized and distributed paths without either mutating it. */
export function cloneWeights(W: WeightArrays): WeightArrays {
  return {
    w: new Float64Array(W.w),
    b: new Float64Array(W.b),
    u: new Float64Array(W.u),
    ub: new Float64Array(W.ub),
  };
}

function gradBuffers(): WeightArrays {
  return {
    w: new Float64Array(C * FEATURES),
    b: new Float64Array(C),
    u: new Float64Array(FEATURES),
    ub: new Float64Array(1),
  };
}

function shipRows(rows: readonly PreparedRow[]): Array<Omit<PreparedRow, "feats"> & { feats: number[] }> {
  return rows.map((r) => ({
    receiptId: r.receiptId,
    lineIndex: r.lineIndex,
    labels: r.labels,
    feats: Array.from(r.feats),
    targetUsable: r.targetUsable,
    grade: r.grade,
    survival: r.survival,
    text: r.text,
  }));
}

/** Centralized reference (single thread, flat plan). `init` lets an incremental
 *  run start from a pre-change weight snapshot instead of a fresh init. */
export function trainReference(
  rows: readonly PreparedRow[],
  plan: readonly GlobalBatch[],
  seed = 1234,
  init?: WeightArrays,
): TrainResult {
  const t0 = performance.now();
  const W = init ? cloneWeights(init) : makeWeights(seed);
  const g = gradBuffers();
  const consumed = new Map<number, number>();
  let totalLoss = 0;

  for (const batch of plan) {
    zeroGrad(g);
    for (const ri of batch.rowIndexes) {
      totalLoss += rowGradient(W, rows[ri]!, 1, g);
      consumed.set(ri, (consumed.get(ri) ?? 0) + 1);
    }
    applyUpdate(W, g, batch.rowIndexes.length || 1);
  }
  return { weights: W, consumed, elapsedMs: performance.now() - t0, seatLoss: [totalLoss] };
}

interface SeatResponse {
  type: "grad";
  batchIndex: number;
  grad: number[];
  loss: number;
  consumed: number;
}

/** Start `seats` persistent seat workers and init each with the shared plan. */
async function spawnSeats(
  rows: readonly PreparedRow[],
  plan: readonly GlobalBatch[],
  ownedMask: Int32Array | Uint8Array,
  seats: number,
): Promise<Worker[]> {
  const ship = shipRows(rows);
  const planShip = plan.map((b) => ({ round: b.round, step: b.step, rowIndexes: [...b.rowIndexes] }));
  const workers: Worker[] = [];
  for (let s = 0; s < seats; s++) {
    const w = new Worker(SEAT_URL, { workerData: {} });
    const mask = new Uint8Array(rows.length);
    for (let i = 0; i < rows.length; i++) mask[i] = ownedMask[i] === s ? 1 : 0;
    await new Promise<void>((resolve, reject) => {
      w.once("error", reject);
      w.once("message", (m: { type: string }) => {
        if (m.type === "ready") resolve();
        else reject(new Error(`unexpected seat init ${m.type}`));
      });
      w.postMessage({ type: "init", rows: ship, owned: Array.from(mask), plan: planShip });
    });
    workers.push(w);
  }
  return workers;
}

/**
 * Distributed training. `ownedMask` maps each row index to the seat that owns
 * it (values in [0, seats)). `seats` worker threads execute in parallel; the
 * coordinator reduces their partial gradients per global step.
 */
export async function trainDistributed(
  rows: readonly PreparedRow[],
  plan: readonly GlobalBatch[],
  ownedMask: Int32Array | Uint8Array,
  seats: number,
  seed = 1234,
  init?: WeightArrays,
): Promise<TrainResult> {
  if (seats <= 1) {
    // Single-seat is the reference itself; still go through the worker loop so
    // the reported path is consistent.
  }
  const t0 = performance.now();
  const W = init ? cloneWeights(init) : makeWeights(seed);
  const workers = await spawnSeats(rows, plan, ownedMask, seats);
  const recomputePooled = gradBuffers();
  void recomputePooled;
  const consumed = new Map<number, number>();
  const seatLoss: number[] = new Array(seats).fill(0);
  let flat = flattenWeights(W);
  const gFlat = new Float64Array(GRAD_LEN);

  const step = async (batch: GlobalBatch, batchIndex: number): Promise<void> => {
    const responses = await Promise.all(
      workers.map(
        (w, s) =>
          new Promise<SeatResponse>((resolve, reject) => {
            const onMsg = (m: any): void => {
              if (m.type === "grad" && m.batchIndex === batchIndex) {
                w.off("message", onMsg);
                resolve(m as SeatResponse);
              } else if (m.type === "error") {
                w.off("message", onMsg);
                reject(new Error(m.error));
              }
            };
            w.on("message", onMsg);
            w.postMessage({ type: "step", batchIndex, weights: Array.from(flat) });
            void s;
          }),
      ),
    );
    gFlat.fill(0);
    for (let s = 0; s < seats; s++) {
      const r = responses[s]!;
      for (let i = 0; i < GRAD_LEN; i++) gFlat[i]! += r.grad[i]!;
      seatLoss[s]! += r.loss;
    }
    for (const ri of batch.rowIndexes) {
      if (ownedMask[ri]! >= 0 && ownedMask[ri]! < seats) {
        consumed.set(ri, (consumed.get(ri) ?? 0) + 1);
      }
    }
    applyUpdate(W, weightsFromFlat(gFlat), batch.rowIndexes.length || 1);
    flat = flattenWeights(W);
  };

  for (let bi = 0; bi < plan.length; bi++) {
    await step(plan[bi]!, bi);
  }

  await Promise.all(
    workers.map(async (w) => {
      w.postMessage({ type: "exit" });
      await w.terminate();
    }),
  );

  return { weights: unflattenWeights(flattenWeights(W)), consumed, elapsedMs: performance.now() - t0, seatLoss };
}

export function usableCpus(requested = 4): number {
  const n = os.cpus()?.length ?? 1;
  return Math.max(1, Math.min(n, requested));
}
