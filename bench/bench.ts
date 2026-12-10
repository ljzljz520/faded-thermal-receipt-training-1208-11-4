// Speed benchmark: the full pipeline — load/generate the 2400 receipt rows,
// build the shared 4-round plan, train the 3-seat distributed model, and
// validate on the held-out fade set — timed end to end against the contract's
// 12 s ceiling on a 4-core budget.
//
// Run: node bench/bench.ts [cores]

import { generatePairs, generateHoldout } from "../src/data/generate.ts";
import { prepareRows } from "../src/ml/model.ts";
import { buildGlobalBatches, layoutOwnership } from "../src/ml/plan.ts";
import { trainDistributed } from "../src/ml/engine.ts";
import { gradeReport, scoreHoldout, compareScores } from "../src/ml/evaluate.ts";
import { ROUNDS, SEATS, SPEED_BUDGET_MS, TRAIN_ROWS } from "../src/core/config.ts";

export interface BenchResult {
  readonly cores: number;
  readonly rows: number;
  readonly rounds: number;
  readonly elapsedMs: number;
  readonly trainMs: number;
  readonly validateMs: number;
  readonly withinBudget: boolean;
  readonly holdoutItems: number;
}

export async function runBench(cores: number): Promise<BenchResult> {
  const budget = Math.max(1, cores);
  const t0 = performance.now();

  const pairs = generatePairs();
  const rows = prepareRows(pairs);
  const plan = buildGlobalBatches(rows.length);
  const own = layoutOwnership(rows, SEATS, "sharded");
  const hold = prepareRows(generateHoldout());
  const prepMs = performance.now() - t0;

  const tTrain = performance.now();
  // Distribute across at most `budget` workers, capped at the seat count.
  const dist = await trainDistributed(rows, plan, own, Math.min(SEATS, budget));
  const trainMs = performance.now() - tTrain;

  const tVal = performance.now();
  // Full validation on the hold-out (and a self-comparison to exercise the score
  // path the distributed-vs-reference contract uses).
  const s = scoreHoldout(dist.weights, hold);
  compareScores(s, s);
  gradeReport(dist.weights, hold, 1);
  gradeReport(dist.weights, hold, 2);
  gradeReport(dist.weights, hold, 3);
  const validateMs = performance.now() - tVal;

  const elapsedMs = performance.now() - t0;
  void prepMs;
  return {
    cores: budget,
    rows: rows.length,
    rounds: ROUNDS,
    elapsedMs,
    trainMs,
    validateMs,
    withinBudget: elapsedMs <= SPEED_BUDGET_MS,
    holdoutItems: s.length,
  };
}

if (process.argv[1]?.endsWith("bench.ts")) {
  const cores = Number(process.argv[2] ?? 4);
  runBench(cores).then((r) => {
    console.log(`rows=${r.rows} (target ${TRAIN_ROWS}) rounds=${r.rounds} cores=${r.cores}`);
    console.log(`train=${r.trainMs.toFixed(0)}ms validate=${r.validateMs.toFixed(0)}ms total=${r.elapsedMs.toFixed(0)}ms budget=${SPEED_BUDGET_MS}ms`);
    console.log(r.withinBudget ? "PASS within budget" : "FAIL over budget");
    process.exitCode = r.withinBudget ? 0 : 1;
  });
}
