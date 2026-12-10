// Types shared across the bench: a faded receipt sheet, its lines (rows), the
// per-character glyph payloads used by "逐字预测", and the model/training
// protocol representations.

import type { FadeGrade } from "./config.ts";

/** One printed line of a receipt, after fade. A line holds 8-20 glyphs; each
 *  glyph carries its own 5x5 faded ink block, so per-character prediction is
 *  literal rather than aggregated. */
export interface LineRow {
  readonly receiptId: number;
  readonly lineIndex: number;
  /** Original, pre-fade text of this line. */
  readonly text: string;
  /** Per-character class labels (indices into the alphabet). */
  readonly labels: number[];
  /** Faded ink for every glyph: labels.length blocks of 25 values, [0,1]. */
  readonly glyphs: Float32Array;
  /** Share of original ink pixels that survived fade across the whole line. */
  readonly inkSurvival: number;
  /** Independent verified degradation grade for this line, 1..3. */
  readonly grade: FadeGrade;
  /** Human-verified: is the line usable (可用) as printed? */
  readonly usable: boolean;
  /** Human-verified: does the line need review (需核)? */
  readonly needsReview: boolean;
}

export interface Receipt {
  readonly id: number;
  readonly rows: LineRow[];
  /** Global mean brightness of the faded sheet, in [0,1]. */
  readonly brightness: number;
  /** Cross-copy group id: an original and all its reprints share it. */
  readonly groupId: number;
  /** -1 for an original scan, else the id of the sheet it was copied from. */
  readonly copyOf: number;
}

export interface Dataset {
  /** The 60 paired sheets (training data, 2400 rows). */
  readonly train: Receipt[];
  /** Independently faded held-out sheets, never seen in training. */
  readonly holdout: Receipt[];
}

/** Serialized model weights (float64 keeps the distributed/reference sum
 *  differences far below the 6e-4 contract). */
export interface Weights {
  readonly w: Float64Array; // [numClasses][FEATURES]
  readonly b: Float64Array; // [numClasses]
  readonly u: Float64Array; // [FEATURES] usable head
  readonly ub: Float64Array; // [1]
}

/** Per-item consumption ledger: receiptId:lineIndex -> times consumed. */
export type Ledger = Map<string, number>;

export function rowKey(r: Pick<LineRow, "receiptId" | "lineIndex">): string {
  return `${r.receiptId}:${r.lineIndex}`;
}

/** Flatten a glyph block back into a per-pixel Float32Array view offset. */
export function glyphOffset(ci: number): number {
  return ci * 25;
}
