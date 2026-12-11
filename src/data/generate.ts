// Builds the pre-paired thermal receipt sheets plus an independently faded
// holdout. Sheets are emitted in brightness order ("按画面亮度配好对" — paired
// and ordered by photographed brightness) so folds and seat layouts can be
// balanced against a fixed brightness ladder.
//
// Every sheet carries a cross-copy group id; reprints ("复照") reuse the
// original order id and group so they can be reconciled during retraining.

import {
  LINES_PER_RECEIPT,
  NUM_PAIRS,
  NUM_CALIBRATION_SETS,
  CALIBRATION_PAPERS,
  CALIBRATION_FAINT_SET,
  type FadeGrade,
} from "../core/config.ts";
import { fadeGlyph } from "../core/fade.ts";
import { mulberry32, hashSeed, shuffled, type Rng } from "../core/rng.ts";
import type { LineRow, Receipt } from "../core/types.ts";
import { CHAR_INDEX, NUM_CLASSES } from "../core/alphabet.ts";
import { classifySurvival } from "../core/labels.ts";

const HANZI = ["收", "银", "小", "票", "热", "敏", "单", "客", "场"];
const ALNUM = "0123456789AK";

function lineText(rng: Rng): string {
  const len = 8 + rng.int(13); // 8..20 glyphs
  const chars: string[] = [];
  for (let i = 0; i < len; i++) {
    if (i < 4 && rng.next() < 0.7) {
      chars.push(HANZI[rng.int(HANZI.length)]!);
    } else {
      chars.push(ALNUM[rng.int(ALNUM.length)]!);
    }
  }
  return chars.join("");
}

function lineGrades(rng: Rng): FadeGrade[] {
  const grades: FadeGrade[] = [];
  const n = LINES_PER_RECEIPT;
  const n1 = Math.round(n * 0.45);
  const n2 = Math.round(n * 0.35);
  for (let i = 0; i < n; i++) {
    grades.push(i < n1 ? 1 : i < n1 + n2 ? 2 : 3);
  }
  return shuffled(grades, rng);
}

export function buildRow(
  receiptId: number,
  li: number,
  text: string,
  grade: FadeGrade,
  aged: number,
  salt = 0,
): LineRow {
  const chars = text.split("");
  const glyphs = new Float32Array(chars.length * 25);
  const labels: number[] = [];
  let inkSum = 0;
  for (let ci = 0; ci < chars.length; ci++) {
    const ch = chars[ci]!;
    const f = fadeGlyph(ch, grade, hashSeed(receiptId, li, ci, salt), aged);
    labels.push(charIndex(ch));
    inkSum += f.survival;
    glyphs.set(f.ink, ci * 25);
  }
  const inkSurvival = chars.length ? inkSum / chars.length : 0;
  const lbl = classifySurvival(inkSurvival);
  return {
    receiptId,
    lineIndex: li,
    text,
    labels,
    glyphs,
    inkSurvival,
    grade,
    usable: lbl.usable,
    needsReview: grade >= 2 && !lbl.usable,
  };
}

function charIndex(ch: string): number {
  const i = CHAR_INDEX.get(ch);
  return i === undefined ? 0 : i % NUM_CLASSES;
}

function meanBrightness(rows: LineRow[]): number {
  let sum = 0;
  let n = 0;
  for (const r of rows) {
    for (let i = 0; i < r.glyphs.length; i++) {
      sum += r.glyphs[i]!;
      n++;
    }
  }
  return n ? sum / n : 0;
}

function byBrightness(rs: Receipt[]): Receipt[] {
  return rs.slice().sort((a, b) => a.brightness - b.brightness || a.id - b.id);
}

function makeReceipt(
  id: number,
  seed: number,
  salt: string,
): Receipt {
  const rng = mulberry32(hashSeed(salt, seed, id));
  const grades = lineGrades(rng);
  // Per-sheet aging severity: a real brightness ladder across the 60 sheets.
  // id is normalized into [-0.16, +0.16], meaning some sheets print darker
  // (aged<0) and some are heavily sun-faded (aged>0), while individual lines
  // keep their independent grade 1/2/3 labels.
  const aged = (id / Math.max(1, NUM_PAIRS - 1) - 0.5) * 0.14;
  const rows: LineRow[] = [];
  for (let li = 0; li < LINES_PER_RECEIPT; li++) {
    rows.push(buildRow(id, li, lineText(rng), grades[li]!, aged));
  }
  return {
    id,
    rows,
    brightness: meanBrightness(rows),
    groupId: id,
    copyOf: -1,
  };
}

/** The 60 pre-paired sheets: 60 x 40 = 2400 training rows. */
export function generatePairs(seed = 20251231): Receipt[] {
  const rs: Receipt[] = [];
  for (let id = 0; id < NUM_PAIRS; id++) {
    rs.push(makeReceipt(id, seed, "pair"));
  }
  return byBrightness(rs);
}

/** Independently faded hold-out sheets (never part of the 60). Distinct id
 *  space and salt so they cannot collide with training data. */
export function generateHoldout(count = 12, seed = 777001): Receipt[] {
  const rs: Receipt[] = [];
  for (let id = NUM_PAIRS; id < NUM_PAIRS + count; id++) {
    rs.push(makeReceipt(id, seed, "holdout"));
  }
  return byBrightness(rs);
}

/** Build a reprint ("复照") of an existing order as a short 8-line slip: same
 *  order id / group, cleaner copy. `corrected` maps line index -> new text
 *  for the two lines the annotator fixed; the other six are unchanged. */
export function reprintSlip(
  original: Receipt,
  corrected: Record<number, string>,
  lines = 8,
  seed = 424242,
): Receipt {
  const rows: LineRow[] = [];
  for (let li = 0; li < lines; li++) {
    const src = original.rows[li]!;
    const text = corrected[li] ?? src.text;
    // A clean reprint is grade 1 and prints little fade (aged = 0).
    rows.push(buildRow(original.id, li, text, 1, 0));
  }
  return {
    id: original.id,
    rows,
    brightness: meanBrightness(rows),
    groupId: original.groupId,
    copyOf: original.id,
  };
}

// --- re-scan intake (补扫受理) --------------------------------------------
//
// The archivist submits re-shot, human-confirmed-character lines. A submission
// is a clean (grade 1) line on the ORIGINAL paper, with the same
// (receiptId, lineIndex) key as the sheet it was re-photographed from, so a
// consumer can tell a fresh sample (new key) from a corrected, already-seen one.

/** One submitted calibration line: a clear, human-confirmed re-shot of an
 *  existing receipt line. */
export interface CalibrationLine {
  readonly setIndex: number;
  readonly receiptId: number;
  readonly lineIndex: number;
  readonly text: string;
  readonly row: LineRow;
  /** Which human fade grade the source line was originally tagged with. */
  readonly sourceGrade: FadeGrade;
  /** True when this set is a second exposure of an already-photographed paper. */
  readonly isSecondExposure: boolean;
  /** True for the deliberately faint set (drives the one-row tail batch). */
  readonly isFaint: boolean;
}

/**
 * The 30 calibration image sets, each carrying its clarity/grade tag. 29
 * distinct papers plus ONE second exposure of the first paper at the same line
 * (`copyOf`/duplicate key), so the batch contains a genuine "同纸两次曝光" pair.
 * Text comes from the paired training sheet; the submitted glyphs are clean
 * re-shots. The faint set prints at the faintest grade so the incremental plan,
 * which isolates the lowest-survival row, ends on a single very faint tail row.
 */
export function generateCalibrationSets(
  pairs: readonly Receipt[],
): CalibrationLine[] {
  if (pairs.length < CALIBRATION_PAPERS) {
    throw new Error(`need at least ${CALIBRATION_PAPERS} paired sheets`);
  }
  const lines: CalibrationLine[] = [];
  const seen = new Set<string>();
  for (let s = 0; s < NUM_CALIBRATION_SETS; s++) {
    // Sets 0..28 -> papers 0..28; the last set is a second exposure of paper 0's
    // first line (same physical paper, shot again).
    const paper = s < CALIBRATION_PAPERS ? s : 0;
    const li = s < CALIBRATION_PAPERS ? s % 8 : 0;
    const orig = pairs[paper]!;
    const src = orig.rows[li]!;
    const grade: FadeGrade = s === CALIBRATION_FAINT_SET ? 3 : 1;
    const key = `${orig.id}:${li}`;
    const row = buildRow(orig.id, li, src.text, grade, 0, hashSeed("calib", s));
    lines.push({
      setIndex: s,
      receiptId: orig.id,
      lineIndex: li,
      text: src.text,
      row,
      sourceGrade: grade,
      isSecondExposure: seen.has(key),
      isFaint: s === CALIBRATION_FAINT_SET,
    });
    seen.add(key);
  }
  return lines;
}

export interface IntakeBatch {
  readonly receiptId: number;
  readonly rows: LineRow[];
}

/** A press of 200 re-shot images arriving at once. `base` continues the id space
 *  above the hold-out so a wave never collides with training data. */
export function generateIntakeWave(
  count: number,
  base = 100_000,
  seed = 5150,
  linesPer = 4,
): IntakeBatch[] {
  const out: IntakeBatch[] = [];
  for (let k = 0; k < count; k++) {
    const id = base + k;
    const rng = mulberry32(hashSeed("intake", seed, k));
    const rows: LineRow[] = [];
    for (let li = 0; li < linesPer; li++) {
      rows.push(buildRow(id, li, lineText(rng), 1, 0, hashSeed("intakeglyph", seed, k)));
    }
    out.push({ receiptId: id, rows });
  }
  return out;
}
