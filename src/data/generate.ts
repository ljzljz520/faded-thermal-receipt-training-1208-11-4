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

function buildRow(
  receiptId: number,
  li: number,
  text: string,
  grade: FadeGrade,
  aged: number,
): LineRow {
  const chars = text.split("");
  const glyphs = new Float32Array(chars.length * 25);
  const labels: number[] = [];
  let inkSum = 0;
  for (let ci = 0; ci < chars.length; ci++) {
    const ch = chars[ci]!;
    const f = fadeGlyph(ch, grade, hashSeed(receiptId, li, ci), aged);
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
