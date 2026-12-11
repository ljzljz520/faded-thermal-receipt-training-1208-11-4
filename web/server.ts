// Zero-dependency HTTP server for the bench UI and JSON API. Node's native
// type stripping runs the .ts service directly (no build step).
//
//   GET  /api/health
//   GET  /api/overview                 dataset + contract summary
//   GET  /api/layout?kind=sharded      seat row distribution for a layout
//   POST /api/compare {layout}         distributed vs centralized diff
//   GET  /api/validate                 three verified grade reports
//   POST /api/reprint {correctedLines} reprint retrain trace
//   GET  /api/predict?layout=sharded    per-glyph hold-out predictions
//   POST /api/bench {cores}            full pipeline timing
//   GET  /api/intake                   calibration sets + recognition threshold
//   POST /api/intake/compare {}        centralized vs 2-seat incremental check
//   POST /api/intake/submit {sets}     submit confirmed re-shot lines
//   POST /api/intake/wave {count}      200-image concurrency stress
//   GET  /api/dispatch                 current re-scan work orders
//   *    /                            static UI

import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join, normalize } from "node:path";
import { BenchService } from "../src/ml/service.ts";
import { runBench } from "../bench/bench.ts";
import { SPEED_BUDGET_MS, SCORE_TOLERANCE, TRAIN_ROWS, NUM_PAIRS, SEATS, FADE_GRADES, INTAKE_BUDGET_MS, INTAKE_WAVE, RECOGNITION_THRESHOLD, INCREMENTAL_SCORE_TOLERANCE } from "../src/core/config.ts";
import { prepareRow } from "../src/ml/model.ts";

const memoryCache: { svc?: BenchService; trained?: Map<string, ReturnType<BenchService["reference"]>> } = {};

function getService(): BenchService {
  if (!memoryCache.svc) memoryCache.svc = new BenchService();
  return memoryCache.svc;
}

const __dirname = dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = join(__dirname, "..", "web");

function json(res: import("node:http").ServerResponse, status: number, body: unknown): void {
  const s = JSON.stringify(body);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "access-control-allow-origin": "*",
  });
  res.end(s);
}

function readBody(req: import("node:http").IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    let data = "";
    req.on("data", (c: Buffer) => {
      data += c.toString("utf8");
      if (data.length > 1_000_000) reject(new Error("body too large"));
    });
    req.on("end", () => {
      if (!data) return resolve({});
      try {
        resolve(JSON.parse(data));
      } catch {
        reject(new Error("invalid JSON"));
      }
    });
    req.on("error", reject);
  });
}

const CONTENT_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};

function serveStatic(res: import("node:http").ServerResponse, urlPath: string): void {
  const rel = urlPath === "/" ? "/index.html" : urlPath;
  // Prevent path traversal: normalize then require it stay within WEB_ROOT.
  const safe = normalize(rel).replace(/^\.\.(\/|\\|$)/, "");
  const file = join(WEB_ROOT, safe);
  if (!file.startsWith(WEB_ROOT)) {
    res.writeHead(403).end("forbidden");
    return;
  }
  try {
    const ext = file.slice(file.lastIndexOf("."));
    const body = readFileSync(file);
    res.writeHead(200, { "content-type": CONTENT_TYPES[ext] ?? "application/octet-stream" });
    res.end(body);
  } catch {
    res.writeHead(404).end("not found");
  }
}

export function createBenchServer(): import("node:http").Server {
  return createServer(async (req, res) => {
    const url = new URL(req.url ?? "/", "http://localhost");
    const p = url.pathname;
    try {
      if (p === "/api/health") return json(res, 200, { ok: true });

      if (p === "/api/overview") {
        const svc = getService();
        return json(res, 200, {
          pairs: NUM_PAIRS,
          rows: TRAIN_ROWS,
          seats: SEATS,
          holdoutRows: svc.holdRows.length,
          grades: FADE_GRADES,
          tolerance: SCORE_TOLERANCE,
          speedBudgetMs: SPEED_BUDGET_MS,
          layouts: ["pooled", "sharded", "skewed"],
        });
      }

      if (p === "/api/layout") {
        const svc = getService();
        const kind = (url.searchParams.get("kind") ?? "sharded") as "pooled" | "sharded" | "skewed";
        return json(res, 200, {
          kind,
          seats: svc.seatRows(kind),
          // per-seat grade mix so the UI can show where faint lines landed
          grades: seatGradeMix(svc, kind),
        });
      }

      if (p === "/api/compare" && req.method === "POST") {
        const svc = getService();
        const body = (await readBody(req)) as { layout?: "pooled" | "sharded" | "skewed" };
        const layout = body.layout ?? "sharded";
        const c = await svc.compare(layout);
        return json(res, 200, c);
      }

      if (p === "/api/validate") {
        const svc = getService();
        return json(res, 200, svc.validate());
      }

      if (p === "/api/reprint" && req.method === "POST") {
        const svc = getService();
        const body = (await readBody(req)) as { correctedLines?: number[]; ignoreLedger?: boolean; receiptIndex?: number };
        return json(res, 200, svc.reprintRetrain(body));
      }

      if (p === "/api/predict") {
        const svc = getService();
        const layout = (url.searchParams.get("layout") ?? "sharded") as "pooled" | "sharded" | "skewed";
        const limit = Math.min(80, Number(url.searchParams.get("limit") ?? 24));
        // Lazily cache trained weights per layout for prediction rendering.
        if (!memoryCache.trained) memoryCache.trained = new Map();
        let w = memoryCache.trained.get(layout);
        if (!w) {
          w = await svc.train(layout);
          memoryCache.trained.set(layout, w);
        }
        return json(res, 200, { layout, items: svc.predictions(w.weights, limit) });
      }

      if (p === "/api/bench" && req.method === "POST") {
        const body = (await readBody(req)) as { cores?: number };
        const cores = body.cores ?? 4;
        const r = await runBench(cores);
        return json(res, 200, r);
      }

      // --- re-scan intake (补扫受理窗口) -----------------------------------
      if (p === "/api/intake") {
        const svc = getService();
        return json(res, 200, {
          sets: svc.calibrationSets(),
          threshold: RECOGNITION_THRESHOLD,
          tolerance: INCREMENTAL_SCORE_TOLERANCE,
          budgetMs: INTAKE_BUDGET_MS,
          wave: INTAKE_WAVE,
          state: svc.intakeState(),
        });
      }

      if (p === "/api/intake/compare" && req.method === "POST") {
        const svc = getService();
        const body = (await readBody(req)) as { seats?: number; tailSize?: number };
        const rep = await svc.incrementalCheck(body);
        // Trim the heavy weight arrays out of the JSON response; the page only
        // needs the aggregate numbers and the dispatched boxes.
        return json(res, 200, {
          steps: rep.steps,
          rows: rep.rows,
          tailSize: rep.tailSize,
          tailSurvival: rep.tailSurvival,
          diff: rep.diff,
          tolerance: rep.tolerance,
          withinTolerance: rep.withinTolerance,
          dispatchedMatch: rep.dispatchedMatch,
          centralizedDispatched: rep.centralizedDispatched,
          distributedDispatched: rep.distributedDispatched,
          centralizedMs: rep.centralized.elapsedMs,
          distributedMs: rep.distributed.elapsedMs,
          workOrders: rep.centralized.dispatched.slice(0, 12),
          workOrderCount: rep.centralized.dispatched.length,
        });
      }

      if (p === "/api/intake/submit" && req.method === "POST") {
        const svc = getService();
        const body = (await readBody(req)) as { sets?: number[] };
        const submitted = await svc.submitCalibrationSets(body.sets ?? []);
        return json(res, 200, submitted[0] ?? { version: svc.intakeState().version, workOrders: svc.currentDispatch() });
      }

      if (p === "/api/intake/wave" && req.method === "POST") {
        const svc = getService();
        const body = (await readBody(req)) as { count?: number };
        const rep = await svc.throughputWave(body.count ?? INTAKE_WAVE);
        return json(res, 200, rep);
      }

      if (p === "/api/dispatch") {
        const svc = getService();
        const orders = svc.currentDispatch();
        return json(res, 200, {
          state: svc.intakeState(),
          count: orders.reduce((n, o) => n + o.boxes.length, 0),
          workOrders: orders.slice(0, 40),
          orderCount: orders.length,
        });
      }

      if (p.startsWith("/api/")) return json(res, 404, { error: "unknown endpoint" });
      return serveStatic(res, p);
    } catch (err) {
      return json(res, 500, { error: (err as Error).message });
    }
  });
}

function seatGradeMix(svc: BenchService, kind: "pooled" | "sharded" | "skewed"): Array<Array<{ grade: number; count: number }>> {
  const own = svc.ownership(kind);
  const mix: Array<Record<number, number>> = Array.from({ length: SEATS }, () => ({ 1: 0, 2: 0, 3: 0 }));
  svc.trainRows.forEach((row, i) => {
    const seat = own[i]!;
    mix[seat]![row.grade] = (mix[seat]![row.grade] ?? 0) + 1;
  });
  return mix.map((m) => [1, 2, 3].map((g) => ({ grade: g, count: m[g] ?? 0 })));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const port = Number(process.env.PORT ?? 4173);
  const server = createBenchServer();
  server.listen(port, () => {
    console.log(`thermal-receipt fade bench → http://localhost:${port}`);
  });
}
