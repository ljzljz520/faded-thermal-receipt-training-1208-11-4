// Service layer: assembles every capability the bench exposes so both the HTTP
// server and the tests drive the same code paths.
//
//  * layout + train    flexible seat distribution (pooled / sharded / skewed)
//  * compare           distributed vs centralized per-item hold-out scores
//  * validate          three verified fade grades -> usable / review / min score
//  * reprint retrain   annotation correction without re-weighting old lines
//  * speed benchmark   full 2400-row run against the 12 s / 4-core budget

import { generatePairs, generateHoldout, reprintSlip } from "../data/generate.ts";
import type { Receipt } from "../core/types.ts";
import {
  type PreparedRow,
  makeWeights,
  prepareRow,
  prepareRows,
  predictRow,
} from "../ml/model.ts";
import { buildGlobalBatches, layoutOwnership, type LayoutKind } from "../ml/plan.ts";
import { trainReference, trainDistributed, usableCpus } from "../ml/engine.ts";
import { scoreHoldout, compareScores, gradeReport } from "../ml/evaluate.ts";
import {
  buildLedger,
  retrainFromReprint,
  rowGlyphAccuracy,
  type ConsumptionLedger,
} from "../ml/retrain.ts";
import { SCORE_TOLERANCE, SEATS } from "../core/config.ts";
import { ALPHABET } from "../core/alphabet.ts";

/** A prepared model state cached per (seed, layout) run. */
interface TrainedRun {
  readonly layout: LayoutKind;
  readonly weights: ReturnType<typeof makeWeights>;
  readonly consumed: Map<number, number>;
  readonly seatLoss: number[];
  readonly elapsedMs: number;
  readonly seatRows: number[];
}

export class BenchService {
  readonly pairs: Receipt[];
  readonly holdout: Receipt[];
  readonly trainRows: PreparedRow[];
  readonly holdRows: PreparedRow[];
  private readonly batchPlan: ReturnType<typeof buildGlobalBatches>;
  private readonly referenceCache: TrainedRun;
  private readonly ledgerCache: ConsumptionLedger;

  readonly seed: number;
  readonly initSeed: number;

  constructor(seed = 20251231, initSeed = 1234) {
    this.seed = seed;
    this.initSeed = initSeed;
    this.pairs = generatePairs(seed);
    this.holdout = generateHoldout(12, 777001);
    this.trainRows = prepareRows(this.pairs);
    this.holdRows = prepareRows(this.holdout);
    this.batchPlan = buildGlobalBatches(this.trainRows.length);
    this.referenceCache = this.reference();
    this.ledgerCache = buildLedger(this.trainRows, this.referenceCache.consumed);
  }

  get rows(): number {
    return this.trainRows.length;
  }

  /** Seat ownership for a layout. */
  ownership(layout: LayoutKind): Uint8Array {
    const own = layoutOwnership(this.trainRows, SEATS, layout, 20260101);
    // layoutOwnership returns Int32Array of seat ids; engine wants Uint8Array of
    // the same values.
    const out = new Uint8Array(own.length);
    for (let i = 0; i < own.length; i++) out[i] = own[i]!;
    return out;
  }

  seatRows(layout: LayoutKind): number[] {
    const own = this.ownership(layout);
    const counts = new Array(SEATS).fill(0);
    for (let i = 0; i < own.length; i++) counts[own[i]!]!++;
    return counts;
  }

  /** Centralized reference from the same initial weights + same plan. */
  reference(): TrainedRun {
    const r = trainReference(this.trainRows, this.batchPlan, this.initSeed);
    return {
      layout: "pooled",
      weights: r.weights,
      consumed: r.consumed,
      seatLoss: r.seatLoss,
      elapsedMs: r.elapsedMs,
      seatRows: [this.rows, 0, 0],
    };
  }

  async train(layout: LayoutKind): Promise<TrainedRun> {
    const own = this.ownership(layout);
    const seats = Math.min(SEATS, usableCpus(4));
    const r = await trainDistributed(this.trainRows, this.batchPlan, own, seats, this.initSeed);
    return {
      layout,
      weights: r.weights,
      consumed: r.consumed,
      seatLoss: r.seatLoss,
      elapsedMs: r.elapsedMs,
      seatRows: this.seatRows(layout),
    };
  }

  /** Build (and cache) the "already consumed" ledger from the reference run. */
  ledger(): ConsumptionLedger {
    return this.ledgerCache;
  }

  /** Distributed-vs-reference comparison over the hold-out, per item. */
  async compare(layout: LayoutKind): Promise<CompareResult> {
    const [ref, dist] = [this.reference(), await this.train(layout)];
    const sRef = scoreHoldout(ref.weights, this.holdRows);
    const sDist = scoreHoldout(dist.weights, this.holdRows);
    const diff = compareScores(sDist, sRef, SCORE_TOLERANCE);
    return { layout, diff, refMs: ref.elapsedMs, distMs: dist.elapsedMs, seatRows: dist.seatRows };
  }

  /** Three-grade verification on the hold-out. */
  validate(weights = this.reference().weights): ValidationResult {
    const grades = [1, 2, 3] as const;
    return {
      grades: grades.map((g) => gradeReport(weights, this.holdRows, g)),
    };
  }

  /** Reprint retrain: correct two of eight lines, keep the other six unchanged. */
  reprintRetrain(opts: {
    receiptIndex?: number;
    correctedLines?: number[];
    epochs?: number;
    lr?: number;
    ignoreLedger?: boolean;
  } = {}): ReprintResult {
    const snapshot = this.reference();
    const idx = opts.receiptIndex ?? 7;
    const orig = this.pairs[idx]!;
    const correctLines = opts.correctedLines ?? [1, 4];
    const corrected: Record<number, string> = {};
    for (const li of correctLines) {
      corrected[li] = orig.rows[li]!.text + ALPHABET[(li * 7 + 5) % ALPHABET.length]!;
    }
    const slip = reprintSlip(orig, corrected);
    const slipRows = slip.rows.map(prepareRow);
    const ledger = this.ledger();

    const res = retrainFromReprint(snapshot.weights, slipRows, ledger, {
      epochs: opts.epochs ?? 8,
      lr: opts.lr ?? 0.3,
      ignoreLedger: opts.ignoreLedger ?? false,
    });

    const lines = slipRows.map((row, i) => {
      const d = res.decisions[i]!;
      const key = `${row.receiptId}:${row.lineIndex}`;
      return {
        lineIndex: row.lineIndex,
        action: d.action,
        before: ledger.get(key)?.text ?? row.text,
        correctedText: row.text,
        accBefore: rowGlyphAccuracy(snapshot.weights, row),
        accAfter: rowGlyphAccuracy(res.weights, row),
        gradNorm: res.gradNormByKey.get(key) ?? 0,
        appliedCount: res.appliedCounts.get(key) ?? 0,
      };
    });

    return {
      receiptId: orig.id,
      seatRows: [0, 0, 0],
      applied: res.applied.length,
      skipped: res.skipped.length,
      epochs: res.epochs,
      lines,
    };
  }

  /** Hold-out per-glyph predictions given trained weights, for the UI compare. */
  predictions(weights: ReturnType<typeof makeWeights>, limit = 24): PredictionItem[] {
    return this.holdRows.slice(0, limit).map((r) => {
      const pr = predictRow(weights, r);
      return {
        receiptId: r.receiptId,
        lineIndex: r.lineIndex,
        grade: r.grade,
        goldText: r.text,
        predictedText: pr.text,
        confidence: pr.confidence,
        glyphConf: pr.perGlyph,
        glyphGold: r.labels.map((c) => ALPHABET[c] ?? "?"),
      };
    });
  }
}

export interface CompareResult {
  readonly layout: LayoutKind;
  readonly diff: ReturnType<typeof compareScores>;
  readonly refMs: number;
  readonly distMs: number;
  readonly seatRows: number[];
}

export interface ValidationResult {
  readonly grades: ReturnType<typeof gradeReport>[];
}

export interface ReprintResult {
  readonly receiptId: number;
  readonly seatRows: number[];
  readonly applied: number;
  readonly skipped: number;
  readonly epochs: number;
  readonly lines: Array<{
    lineIndex: number;
    action: string;
    before: string;
    correctedText: string;
    accBefore: number;
    accAfter: number;
    gradNorm: number;
    appliedCount: number;
  }>;
}

export interface PredictionItem {
  receiptId: number;
  lineIndex: number;
  grade: number;
  goldText: string;
  predictedText: string;
  confidence: number;
  glyphConf: number[];
  glyphGold: string[];
}
