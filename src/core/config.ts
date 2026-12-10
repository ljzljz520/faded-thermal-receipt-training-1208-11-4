// Central config: dataset shape, fade model, training hyper-parameters, and
// the contract thresholds the bench is validated against. One typed module so
// the UI, server, tests and CLI all agree on the same numbers.

import { NUM_CLASSES } from "./alphabet.ts";

/** Number of pre-paired receipt sheets the bench ships with. */
export const NUM_PAIRS = 60;

/** Lines (printed rows) per receipt. 60 pairs x 40 = 2400 training rows. */
export const LINES_PER_RECEIPT = 40;

/** Total annotated rows: the speed target is tied to this count. */
export const TRAIN_ROWS = NUM_PAIRS * LINES_PER_RECEIPT; // 2400

export const SEATS = 3;

/** Parameter updates the contract requires (4 full passes). */
export const ROUNDS = 4;

/** Independent, human-verified fade grades 1..3; 3 is the faintest. */
export const FADE_GRADES = [1, 2, 3] as const;
export type FadeGrade = (typeof FADE_GRADES)[number];
export const LOWEST_GRADE: FadeGrade = 3;

/** Contract: every per-item score gap (distributed - reference) must satisfy
 *  |gap| < 0.0006.
 */
export const SCORE_TOLERANCE = 0.0006;

/** Per-glyph feature size: 25 faded pixel inks + mean ink + fade grade. */
export const PIXELS = 25;
export const FEATURES = PIXELS + 2; // 27

export const FADE = {
  // Grade -> mean reduction of ink intensity. Chosen so each grade lands cleanly
  // in one verified category band: grade 1 usable, grade 2 needs review,
  // grade 3 (faintest) illegible / minimum recognition.
  meanReduction: { 1: 0.15, 2: 0.55, 3: 0.85 } as Record<FadeGrade, number>,
  // Sigma of per-pixel brightness spread so survival is noisy.
  spread: { 1: 0.04, 2: 0.05, 3: 0.04 } as Record<FadeGrade, number>,
  // Baseline for non-ink pixels.
  inkBase: 0.02,
} as const;

/** Human-verified category bands on glyph-mean survival:
 *  usable (可用)   >= 0.55
 *  needs review (需核) 0.35 .. 0.55
 *  illegible       < 0.35
 */
export const USABLE_SURVIVAL = 0.55;
export const REVIEW_SURVIVAL = 0.35;

/** Independent verifier's minimum acceptable top-1 glyph confidence for a
 *  "minimum recognition score" report on the faintest grade. */
export const MIN_RECOGNITION_FLOOR = 0.08;

export const TRAIN = {
  lr: 0.6,
  l2: 1e-3,
  /** Clip per-row gradient norm so hot rows cannot dominate. */
  clip: 2.5,
  /** Weight of the usable-line BCE head relative to glyph CE. */
  usableLambda: 0.35,
} as const;

/** Hard speed ceiling: full 2400-row / 4-round run on 4 cores. */
export const SPEED_BUDGET_MS = 12_000;
export const SPEED_CORES = 4;

export const NUM_CLASSES_EXPORT = NUM_CLASSES;
