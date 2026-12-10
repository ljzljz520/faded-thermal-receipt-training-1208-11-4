// Seat worker. Persistent, one per seat. Receives the global-batch plan and a
// row table once, then for each global step rebuilds weights from the
// coordinator, accumulates gradients over ONLY the rows it owns inside that
// batch, and posts the partial gradient back. The coordinator sums partials and
// applies one update; that sum is arithmetically the centralized update, so any
// residual difference is float-association noise (~1e-13).
//
// Runs as a TypeScript worker via node's native type stripping, importing the
// same shared model source the coordinator uses.

import { parentPort } from "node:worker_threads";
import { rowGradient, weightsFromFlat, GRAD_LEN, type PreparedRow } from "../ml/model.ts";

let rows: PreparedRow[] = [];
let owned: Uint8Array = new Uint8Array(0);
let plan: Array<{ round: number; step: number; rowIndexes: readonly number[] }> = [];
const weightBuf = new Float64Array(GRAD_LEN);
const weightView = weightsFromFlat(weightBuf);
const gradBuf = new Float64Array(GRAD_LEN);
const gradView = weightsFromFlat(gradBuf);

const port = parentPort!;

port.on("message", (msg: any) => {
  switch (msg.type) {
    case "init": {
      rows = msg.rows as PreparedRow[];
      owned = Uint8Array.from(msg.owned as number[]);
      plan = msg.plan;
      port.postMessage({ type: "ready" });
      break;
    }
    case "step": {
      weightBuf.set(msg.weights as number[]);
      gradBuf.fill(0);
      const batch = plan[msg.batchIndex as number]!;
      let loss = 0;
      let consumed = 0;
      for (const ri of batch.rowIndexes) {
        if (owned[ri] !== 1) continue;
        loss += rowGradient(weightView, rows[ri]!, 1, gradView);
        consumed++;
      }
      port.postMessage({
        type: "grad",
        batchIndex: msg.batchIndex,
        grad: Array.from(gradBuf),
        loss,
        consumed,
      });
      break;
    }
    case "exit":
      port.close();
      break;
    default:
      port.postMessage({ type: "error", error: `unknown msg ${msg.type}` });
  }
});
