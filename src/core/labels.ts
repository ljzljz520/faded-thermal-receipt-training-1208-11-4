// Human-verified fade category bands. An independent verifier assigned each
// line one of three usable-line outcomes from its glyph-mean ink survival:
//
//   usable        survival >= USABLE_SURVIVAL   → 可用
//   needsReview   REVIEW_SURVIVAL .. USABLE     → 需核
//   illegible     survival <  REVIEW_SURVIVAL   → 不可用
//
// Those bands are applied to all three fade grades so the bench can report a
// usable-line / needs-review count and a lowest-recognition score per grade.

import { REVIEW_SURVIVAL, USABLE_SURVIVAL } from "./config.ts";

export type LineCategory = "usable" | "needsReview" | "illegible";

export interface LineLabels {
  readonly category: LineCategory;
  readonly usable: boolean;
  readonly needsReview: boolean;
}

export function classifySurvival(survival: number): LineLabels {
  const category: LineCategory =
    survival >= USABLE_SURVIVAL
      ? "usable"
      : survival >= REVIEW_SURVIVAL
        ? "needsReview"
        : "illegible";
  return {
    category,
    usable: category === "usable",
    needsReview: category === "needsReview",
  };
}
