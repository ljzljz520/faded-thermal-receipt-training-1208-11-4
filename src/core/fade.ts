// Fade simulation. A clean glyph's ink is attenuated by a grade-dependent
// mean reduction plus per-pixel Gaussian noise. `survival` is the mean retained
// ink fraction over the glyph's original ink pixels, a monotone measure of how
// legible the glyph is: grade 1 prints darkest, grade 3 is the faintest grade.
// Human-verified categories are derived from survival (see config thresholds).

import { FADE, type FadeGrade } from "./config.ts";
import { glyphOf } from "./alphabet.ts";
import { mulberry32, hashSeed } from "./rng.ts";

export interface FadedGlyph {
  readonly ink: Float32Array; // 25 values in [0,1]
  readonly survival: number; // mean retained ink fraction, [0,1]
}

export function fadeGlyph(
  ch: string,
  grade: FadeGrade,
  seed: number,
  aged = 0,
): FadedGlyph {
  const g = glyphOf(ch);
  const rng = mulberry32(hashSeed("fade", grade, seed, ch));
  // `aged` shifts every grade's reduction so a whole sheet reads darker/lighter
  // (this is what "画面亮度" measures). Grade ordering is preserved.
  const mean = clamp01(FADE.meanReduction[grade] + aged);
  const sigma = FADE.spread[grade];
  const ink = new Float32Array(25);
  let survivalSum = 0;
  let inkCount = 0;
  for (let i = 0; i < 25; i++) {
    if (g.bits[i] !== 1) {
      ink[i] = FADE.inkBase;
      continue;
    }
    const factor = clamp01(1 - mean + sigma * rng.gauss());
    ink[i] = factor;
    survivalSum += factor;
    inkCount++;
  }
  return {
    ink,
    survival: inkCount ? survivalSum / inkCount : 0,
  };
}

export function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}
