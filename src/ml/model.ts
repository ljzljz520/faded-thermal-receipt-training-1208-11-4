// Linear softmax classifier over per-glyph faded-ink features, plus a scalar
// "usable line" head. All math is Float64 so that summing identical per-row
// gradients across seats versus sequentially yields the centralized result up
// to ~1e-13 — far below the 6e-4 contract.
//
// Per-glyph feature vector (27):
//   [0..24]  faded pixel ink
//   [25]     mean ink of the glyph
//   [26]     fade grade / 3

import { FEATURES, NUM_CLASSES_EXPORT as C, TRAIN } from "../core/config.ts";
import { ALPHABET } from "../core/alphabet.ts";
import type { LineRow } from "../core/types.ts";
import { mulberry32, hashSeed } from "../core/rng.ts";

export const NUM_CLASSES = C;
const W_LEN = C * FEATURES;
export const GRAD_LEN = W_LEN + C + FEATURES + 1;

/** Flat weight bundle; arrays may be private or views over a shared buffer. */
export interface WeightArrays {
  w: Float64Array;
  b: Float64Array;
  u: Float64Array;
  ub: Float64Array;
}

export type GradientArrays = WeightArrays;

export interface PreparedRow {
  readonly receiptId: number;
  readonly lineIndex: number;
  readonly labels: number[];
  readonly feats: Float32Array;
  readonly targetUsable: number;
  readonly grade: number;
  readonly survival: number;
  readonly text: string;
}

export function prepareRow(row: LineRow): PreparedRow {
  const g = row.labels.length;
  const feats = new Float32Array(g * FEATURES);
  for (let ci = 0; ci < g; ci++) {
    let sum = 0;
    for (let i = 0; i < 25; i++) {
      const v = row.glyphs[ci * 25 + i]!;
      feats[ci * FEATURES + i] = v;
      sum += v;
    }
    feats[ci * FEATURES + 25] = sum / 25;
    feats[ci * FEATURES + 26] = row.grade / 3;
  }
  return {
    receiptId: row.receiptId,
    lineIndex: row.lineIndex,
    labels: row.labels,
    feats,
    targetUsable: row.usable ? 1 : 0,
    grade: row.grade,
    survival: row.inkSurvival,
    text: row.text,
  };
}

export function prepareRows(
  receipts: readonly { rows: readonly LineRow[] }[],
): PreparedRow[] {
  const out: PreparedRow[] = [];
  for (const r of receipts) for (const row of r.rows) out.push(prepareRow(row));
  return out;
}

export function makeWeights(seed = 1234, scale = 0.02): WeightArrays {
  const rng = mulberry32(hashSeed("init", seed));
  const w = new Float64Array(W_LEN);
  for (let i = 0; i < w.length; i++) w[i] = rng.gauss() * scale;
  const u = new Float64Array(FEATURES);
  for (let i = 0; i < u.length; i++) u[i] = rng.gauss() * scale;
  return { w, b: new Float64Array(C), u, ub: new Float64Array(1) };
}

export function weightsFromFlat(flat: Float64Array): WeightArrays {
  return {
    w: flat.subarray(0, W_LEN),
    b: flat.subarray(W_LEN, W_LEN + C),
    u: flat.subarray(W_LEN + C, W_LEN + C + FEATURES),
    ub: flat.subarray(W_LEN + C + FEATURES, GRAD_LEN),
  };
}

export function copyWeightsInto(
  dst: Float64Array,
  src: Float64Array,
): void {
  dst.set(src);
}

export function zeroGrad(g: GradientArrays): void {
  g.w.fill(0);
  g.b.fill(0);
  g.u.fill(0);
  g.ub.fill(0);
}

/**
 * Reusable per-row scratch. One instance per thread; `emit` writes the clipped,
 * weighted per-row gradient into `out`. Clipping depends only on the row and
 * current weights, so distributed partial sums are sums of identical terms and
 * equal the centralized sum.
 */
const SCRATCH = {
  x: new Float64Array(FEATURES),
  logits: new Float64Array(C),
  p: new Float64Array(C),
  xm: new Float64Array(FEATURES),
  gw: new Float64Array(W_LEN),
  gb: new Float64Array(C),
  gu: new Float64Array(FEATURES),
  gub: new Float64Array(1),
};

export function rowGradient(
  W: WeightArrays,
  row: PreparedRow,
  weight: number,
  out: GradientArrays,
): number {
  const x = SCRATCH.x;
  const logits = SCRATCH.logits;
  const p = SCRATCH.p;
  const gw = SCRATCH.gw;
  const gb = SCRATCH.gb;
  const gu = SCRATCH.gu;
  const gub = SCRATCH.gub;
  gw.fill(0);
  gb.fill(0);
  gu.fill(0);
  gub[0] = 0;

  const G = row.labels.length;
  let loss = 0;
  for (let ci = 0; ci < G; ci++) {
    const fb = ci * FEATURES;
    for (let f = 0; f < FEATURES; f++) x[f] = row.feats[fb + f]!;
    let maxL = -Infinity;
    for (let c = 0; c < C; c++) {
      let s = W.b[c]!;
      const wb = c * FEATURES;
      for (let f = 0; f < FEATURES; f++) s += W.w[wb + f]! * x[f]!;
      logits[c] = s;
      if (s > maxL) maxL = s;
    }
    let sum = 0;
    for (let c = 0; c < C; c++) {
      const e = Math.exp(logits[c]! - maxL);
      p[c] = e;
      sum += e;
    }
    for (let c = 0; c < C; c++) p[c] = p[c]! / sum;
    const y = row.labels[ci]!;
    loss -= Math.log(Math.max(p[y]!, 1e-12));
    for (let c = 0; c < C; c++) {
      const d = (p[c]! - (c === y ? 1 : 0)) / G;
      gb[c]! += d;
      const wb = c * FEATURES;
      for (let f = 0; f < FEATURES; f++) gw[wb + f]! += d * x[f]!;
    }
  }

  // usable head on glyph-averaged features
  const xm = SCRATCH.xm;
  for (let f = 0; f < FEATURES; f++) xm[f] = 0;
  for (let ci = 0; ci < G; ci++) {
    const fb = ci * FEATURES;
    for (let f = 0; f < FEATURES; f++) xm[f]! += row.feats[fb + f]!;
  }
  for (let f = 0; f < FEATURES; f++) xm[f] = xm[f]! / G;
  let z = W.ub[0]!;
  for (let f = 0; f < FEATURES; f++) z += W.u[f]! * xm[f]!;
  const sig = 1 / (1 + Math.exp(-z));
  loss += TRAIN.usableLambda * bce(sig, row.targetUsable);
  const dS = (sig - row.targetUsable) * TRAIN.usableLambda;
  gub[0] = dS;
  for (let f = 0; f < FEATURES; f++) gu[f] = dS * xm[f]!;

  // norm and clip
  let normSq = 0;
  for (let i = 0; i < W_LEN; i++) normSq += gw[i]! * gw[i]!;
  for (let i = 0; i < C; i++) normSq += gb[i]! * gb[i]!;
  for (let i = 0; i < FEATURES; i++) normSq += gu[i]! * gu[i]!;
  normSq += gub[0]! * gub[0]!;
  const norm = Math.sqrt(normSq) * weight;
  const s = (norm > TRAIN.clip ? TRAIN.clip / norm : 1) * weight;

  for (let i = 0; i < W_LEN; i++) out.w[i]! += gw[i]! * s;
  for (let i = 0; i < C; i++) out.b[i]! += gb[i]! * s;
  for (let i = 0; i < FEATURES; i++) out.u[i]! += gu[i]! * s;
  out.ub[0]! += gub[0]! * s;
  return loss;
}

function bce(p: number, y: number): number {
  const q = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
  return -(y * Math.log(q) + (1 - y) * Math.log(1 - q));
}

export function applyUpdate(
  W: WeightArrays,
  g: GradientArrays,
  batchSize: number,
  lr: number = TRAIN.lr,
  l2: number = TRAIN.l2,
): void {
  const inv = 1 / batchSize;
  for (let i = 0; i < W.w.length; i++) W.w[i]! -= lr * (g.w[i]! * inv + l2 * W.w[i]!);
  for (let i = 0; i < W.b.length; i++) W.b[i]! -= lr * g.b[i]! * inv;
  for (let i = 0; i < W.u.length; i++) W.u[i]! -= lr * (g.u[i]! * inv + l2 * W.u[i]!);
  W.ub[0]! -= lr * g.ub[0]! * inv;
}

export function glyphProbs(W: WeightArrays, row: PreparedRow, ci: number): Float64Array {
  const x = SCRATCH.x;
  const fb = ci * FEATURES;
  for (let f = 0; f < FEATURES; f++) x[f] = row.feats[fb + f]!;
  const logits = SCRATCH.logits;
  let maxL = -Infinity;
  for (let c = 0; c < C; c++) {
    let s = W.b[c]!;
    const wb = c * FEATURES;
    for (let f = 0; f < FEATURES; f++) s += W.w[wb + f]! * x[f]!;
    logits[c] = s;
    if (s > maxL) maxL = s;
  }
  let sum = 0;
  for (let c = 0; c < C; c++) {
    logits[c] = Math.exp(logits[c]! - maxL);
    sum += logits[c]!;
  }
  for (let c = 0; c < C; c++) logits[c] = logits[c]! / sum;
  return logits.slice();
}

export interface PredictedRow {
  text: string;
  confidence: number;
  perGlyph: number[];
}

export function predictRow(W: WeightArrays, row: PreparedRow): PredictedRow {
  const chars: string[] = [];
  const confs: number[] = [];
  for (let ci = 0; ci < row.labels.length; ci++) {
    const p = glyphProbs(W, row, ci);
    let best = 0;
    for (let c = 1; c < p.length; c++) if (p[c]! > p[best]!) best = c;
    chars.push(ALPHABET[best] ?? "?");
    confs.push(p[best]!);
  }
  const conf = confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : 0;
  return { text: chars.join(""), confidence: conf, perGlyph: confs };
}

export function usableProb(W: WeightArrays, row: PreparedRow): number {
  const G = row.labels.length;
  const xm = SCRATCH.xm;
  for (let f = 0; f < FEATURES; f++) xm[f] = 0;
  for (let ci = 0; ci < G; ci++) {
    const fb = ci * FEATURES;
    for (let f = 0; f < FEATURES; f++) xm[f]! += row.feats[fb + f]!;
  }
  for (let f = 0; f < FEATURES; f++) xm[f] = xm[f]! / G;
  let z = W.ub[0]!;
  for (let f = 0; f < FEATURES; f++) z += W.u[f]! * xm[f]!;
  return 1 / (1 + Math.exp(-z));
}

/** Per-item score used for the distributed-vs-reference comparison:
 *  0.8 * mean top-1 glyph confidence + 0.2 * usable-line probability. */
export function rowScore(W: WeightArrays, row: PreparedRow): number {
  const pr = predictRow(W, row);
  return 0.8 * pr.confidence + 0.2 * usableProb(W, row);
}
