// Deterministic PRNG (mulberry32) plus seeded helpers. Every stochastic
// decision in the bench (dataset generation, fold assignment, shuffling,
// synthetic augmentation) draws from one of these so that runs are exactly
// reproducible from the seed alone.

export interface Rng {
  /** uniform in [0,1) */
  next(): number;
  /** uniform integer in [0, n) */
  int(n: number): number;
  /** standard normal */
  gauss(): number;
}

export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  const next = (): number => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    int(n: number): number {
      return Math.floor(next() * n);
    },
    gauss(): number {
      // Box-Muller; guard against log(0)
      const u = 1 - next();
      const v = next();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    },
  };
}

/** Hash an arbitrary string / number mixture into a stable 32-bit seed. */
export function hashSeed(...parts: Array<string | number>): number {
  let h = 2166136261 >>> 0;
  for (const p of parts) {
    const s = typeof p === "number" ? `#${p}` : p;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    h ^= 0x9e;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/** Fisher-Yates shuffle of a copy, deterministic from the given Rng. */
export function shuffled<T>(items: T[], rng: Rng): T[] {
  const out = items.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    const tmp = out[i]!;
    out[i] = out[j]!;
    out[j] = tmp;
  }
  return out;
}
