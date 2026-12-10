// Evaluation on the independently faded hold-out: per-item scores (the
// distributed-vs-reference comparison) and the three-grade validation.
//
// Each verified grade stresses one verdict, with the grade-3 (faintest) score
// as the minimum-recognition floor:
//   grade 1 -> usable-line (可用)
//   grade 2 -> needs-review (需核)
//   grade 3 -> minimum recognition score (最低识别分)

import type { PreparedRow, WeightArrays } from "./model.ts";
import { predictRow, rowScore, usableProb } from "./model.ts";
import type { FadeGrade } from "../core/config.ts";

export interface ItemScore {
  readonly receiptId: number;
  readonly lineIndex: number;
  readonly grade: FadeGrade;
  readonly score: number;
  readonly confidence: number;
  readonly usableP: number;
  readonly predictedText: string;
  readonly goldText: string;
  readonly glyphConf: number[];
}

export function scoreItem(W: WeightArrays, row: PreparedRow): ItemScore {
  const pr = predictRow(W, row);
  return {
    receiptId: row.receiptId,
    lineIndex: row.lineIndex,
    grade: row.grade as FadeGrade,
    score: rowScore(W, row),
    confidence: pr.confidence,
    usableP: usableProb(W, row),
    predictedText: pr.text,
    goldText: row.text,
    glyphConf: pr.perGlyph,
  };
}

export function scoreHoldout(W: WeightArrays, rows: readonly PreparedRow[]): ItemScore[] {
  return rows.map((r) => scoreItem(W, r));
}

export interface DiffReport {
  readonly maxAbsDiff: number;
  readonly meanAbsDiff: number;
  readonly overTolerance: number;
  readonly items: number;
}

/** Per-item score gap (distributed - centralized) matched by insertion order. */
export function compareScores(
  dist: readonly ItemScore[],
  ref: readonly ItemScore[],
  tolerance = 0.0006,
): DiffReport {
  let maxAbs = 0;
  let sumAbs = 0;
  let over = 0;
  for (let i = 0; i < Math.min(dist.length, ref.length); i++) {
    const d = Math.abs(dist[i]!.score - ref[i]!.score);
    if (d > maxAbs) maxAbs = d;
    sumAbs += d;
    if (d >= tolerance) over++;
  }
  return { maxAbsDiff: maxAbs, meanAbsDiff: sumAbs / Math.max(1, dist.length), overTolerance: over, items: dist.length };
}

export interface GradeReport {
  readonly grade: FadeGrade;
  readonly lines: number;
  readonly usableCount: number;
  readonly usableAccuracy: number;
  readonly reviewCount: number;
  readonly reviewPrecision: number;
  readonly reviewRecall: number;
  readonly reviewF1: number;
  /** faintest-grade minimum top-1 glyph confidence */
  readonly minRecognition: number;
  readonly meanConfidence: number;
  readonly glyphAccuracy: number;
}

export function gradeReport(
  W: WeightArrays,
  rows: readonly PreparedRow[],
  grade: FadeGrade,
): GradeReport {
  const subset = rows.filter((r) => r.grade === grade);
  let usableHit = 0;
  let usableCount = 0;
  let reviewPred = 0;
  let reviewGold = 0;
  let reviewHit = 0;
  let minRec = Infinity;
  let confSum = 0;
  let glyphHit = 0;
  let glyphTotal = 0;

  for (const r of subset) {
    const pr = predictRow(W, r);
    const up = usableProb(W, r);
    const predUsable = up >= 0.5 ? 1 : 0;
    const goldUsable = r.targetUsable;
    if (goldUsable === 1) usableCount++;
    if (predUsable === goldUsable) usableHit++;
    const goldReview = goldUsable === 0 && r.grade >= 2 ? 1 : 0;
    if (goldReview) reviewGold++;
    if (predUsable === 0) reviewPred++;
    if (goldReview && predUsable === 0) reviewHit++;
    if (pr.confidence < minRec) minRec = pr.confidence;
    confSum += pr.confidence;
    const predChars = pr.text.split("");
    for (let ci = 0; ci < r.labels.length; ci++) {
      glyphTotal++;
      if ((predChars[ci] ?? "?") === (r.text[ci] ?? "?")) glyphHit++;
    }
  }
  const prec = reviewPred ? reviewHit / reviewPred : 0;
  const rec = reviewGold ? reviewHit / reviewGold : 0;
  return {
    grade,
    lines: subset.length,
    usableCount,
    usableAccuracy: subset.length ? usableHit / subset.length : 0,
    reviewCount: reviewGold,
    reviewPrecision: prec,
    reviewRecall: rec,
    reviewF1: prec + rec ? (2 * prec * rec) / (prec + rec) : 0,
    minRecognition: subset.length ? minRec : 0,
    meanConfidence: subset.length ? confSum / subset.length : 0,
    glyphAccuracy: glyphTotal ? glyphHit / glyphTotal : 0,
  };
}
