// Character vocabulary for Chinese retail thermal receipts. Receipts are
// dominated by hanzi item names plus ASCII digits/letters for quantities,
// prices, times, and order numbers. Each glyph renders deterministically into
// a small low-resolution binary ink map; the fade model then attenuates it.

export interface Glyph {
  readonly ch: string;
  readonly rows: number;
  readonly cols: number;
  readonly bits: Uint8Array; // 1 = ink
}

// 5x5 synthetic stroke patterns. Deliberately distinct silhouettes so the
// pixel-level fade signal differs character to character.
const PATTERNS: Record<string, string[]> = {
  "收": ["11111", "10001", "11101", "10001", "11111"],
  "银": ["11110", "10100", "11110", "10100", "10100"],
  "小": ["00100", "10100", "10100", "00100", "00100"],
  "票": ["11111", "00100", "01110", "00100", "11111"],
  "热": ["11111", "10010", "11101", "10010", "11111"],
  "敏": ["11011", "10001", "11011", "10001", "11011"],
  "单": ["11111", "00100", "01100", "00100", "11111"],
  "客": ["11110", "10010", "11010", "10010", "11110"],
};
// ASCII: digits and a few letters.
const ASCII: Record<string, string[]> = {
  "0": ["111", "101", "101", "101", "111"],
  "1": ["010", "110", "010", "010", "111"],
  "2": ["111", "001", "111", "100", "111"],
  "3": ["111", "001", "111", "001", "111"],
  "4": ["101", "101", "111", "001", "001"],
  "5": ["111", "100", "111", "001", "111"],
  "6": ["111", "100", "111", "101", "111"],
  "7": ["111", "001", "010", "010", "010"],
  "8": ["111", "101", "111", "101", "111"],
  "9": ["111", "101", "111", "001", "111"],
  "A": ["010", "101", "111", "101", "101"],
  "K": ["101", "101", "110", "101", "101"],
  "场": ["11111", "10001", "11111", "10001", "10001"],
  "元": ["111", "010", "010", "010", "111"],
  "分": ["010", "111", "010", "010", "010"],
  "时": ["101", "111", "101", "101", "101"],
};

const ALL: Record<string, string[]> = { ...PATTERNS, ...ASCII };
export const ALPHABET: readonly string[] = Object.keys(ALL);

export const GLYPHS: readonly Glyph[] = ALPHABET.map((ch) => {
  const rows = ALL[ch]!;
  const r = rows.length;
  const c = rows[0]!.length;
  // Pad to a uniform 5x5 grid so every glyph shares one embedding layout.
  const bits = new Uint8Array(25);
  for (let y = 0; y < r; y++) {
    for (let x = 0; x < c; x++) {
      if (rows[y]![x] === "1") bits[y * 5 + x] = 1;
    }
  }
  return { ch, rows: 5, cols: 5, bits };
});

export const CHAR_INDEX: ReadonlyMap<string, number> = new Map(
  ALPHABET.map((ch, i) => [ch, i]),
);

export const NUM_CLASSES = GLYPHS.length;

export function glyphOf(ch: string): Glyph {
  const idx = CHAR_INDEX.get(ch);
  return idx === undefined ? GLYPHS[0]! : GLYPHS[idx]!;
}
