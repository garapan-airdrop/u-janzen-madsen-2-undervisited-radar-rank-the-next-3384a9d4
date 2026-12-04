// Undervisited Radar — Roblox breakout forecaster.
//
// Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out. A game is a "breakout" when its total visits reach 100,000
// within 30 days after the snapshot. Only games with visits < 25,000 are
// eligible, and at most 10 ids may be ranked.
//
// Method (fitted by hand from the 12 practice snapshots shipped with the kit):
// every eligible game is scored by two small linear models over the same
// 20 hand-built features of its 14-day daily-visits series:
//   * a logistic model P(breakout) — how likely the game reaches 100k;
//   * a ridge model of log(1 + future 30-day visits) — how far it gets.
// The two rankings are blended (40% logistic rank, 60% ridge rank). A week
// is declared a "nothing week" (empty list) only when three independent
// signals agree the whole platform is too weak: the best ridge projection
// is far below the visits still needed, established games are shrinking
// week over week, and total platform visits are flat or falling. Otherwise
// the list length (0-10) is chosen to maximise the expected checker score
// under the logistic probabilities.
// Deterministic: no randomness, no network, no clock. Stdlib only.

import { readdirSync, readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";
const ELIGIBLE_MAX_VISITS = 25000;
const BREAKOUT_VISITS = 100000;
const MAX_PICKS = 10;

// --- fitted coefficients (logistic P(breakout), trained on the 12 practice
// snapshots: 2,325 eligible games, 68 breakouts) ---
const LOG_MU = [0, 0.013801, 0.280532, 0.004852, 0.001584, 0.007003, 4.712229, 4.624823, 3.651685, 0.052467, 0.46329, 8.060291, 2.134434, 5.07957, 0.852258, 0.004174, 3.310094, 4.549704, 0.883741, 1.229803];
const LOG_SD = [1, 0.074699, 0.172137, 0.407921, 0.070206, 0.13148, 1.546112, 1.50224, 1.480906, 0.029847, 0.258271, 1.31499, 2.733557, 4.607814, 0.287697, 0.050123, 1.292237, 1.554526, 0.61879, 1.454492];
const LOG_W = [-4.886791, 0.224106, -0.28973, -0.155204, -0.027364, -0.067246, 0.274191, 0.209169, -0.138022, 0.32222, 0.211148, 0.150059, 0.000406, -0.181805, -0.062377, 0.455465, 0.527264, 0.169125, 0.432655, 0.096764];
// --- fitted coefficients (ridge log(1+future30), same training set) ---
const RIDGE_W = [2.414229, 0.909127, 0.163422, -0.656453, 0.677082, -0.520012, 0.352646, -0.275376, -0.027275, 0.252033, 0.390226, 0.020007, 0.058152, -0.024237, 0.03804, 0.893415, 0.631546, 0.386113, 1.109801, 0.027347];

const ENSEMBLE_LOG_WEIGHT = 0.4;
// Nothing-week gate: all three must hold.
const GATE_MAX_RATIO = 0.8;
const GATE_ESTAB_DRIFT = 1.0;
const GATE_PLAT_DRIFT = 1.08;
// Checker position weights 1/log2(i+1), i = 1..10.
const POS_W = [1, 0.63093, 0.5, 0.43068, 0.38685, 0.35621, 0.33333, 0.31546, 0.30103, 0.28906];

function linSlope(pts) {
  const n = pts.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const [x, y] of pts) { sx += x; sy += y; sxx += x * x; sxy += x * y; }
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}

// 20 features of one game's 14-day series. Short series (few nonzero days)
// are shrunk toward a smooth prior: a 2-point "perfect" trend is not evidence.
function features(g) {
  const raw = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const d = raw.length ? raw : [0];
  const n = d.length;
  const nzIdx = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nzIdx.push(i);
  const firstNz = nzIdx.length ? nzIdx[0] : n - 1;
  const m = nzIdx.length;
  const pts = nzIdx.map((i) => [i - firstNz, Math.log(d[i] + 1)]);
  const rawSlope = pts.length >= 2 ? linSlope(pts) : 0;
  let resid = 0;
  const mx = m ? pts.reduce((a, p) => a + p[0], 0) / m : 0;
  const my = m ? pts.reduce((a, p) => a + p[1], 0) / m : 0;
  for (const [x, y] of pts) resid += (y - (my + rawSlope * (x - mx))) ** 2;
  const residStd = Math.sqrt((resid + 4 * 0.3 * 0.3) / (Math.max(1, m - 2) + 4));
  const slope = rawSlope * (m / (m + 2));
  const predLast = my + rawSlope * (n - 1 - firstNz - mx);
  const lastDev = Math.log(d[n - 1] + 1) - predLast;
  const sFirst = pts.length >= 5 ? linSlope(pts.slice(0, 5)) * (5 / 7) : slope;
  const sLast = pts.length >= 5 ? linSlope(pts.slice(-5)) * (5 / 7) : slope;
  const last3 = d.slice(-3).reduce((a, b) => a + b, 0) / 3;
  const last7 = d.slice(-7).reduce((a, b) => a + b, 0) / 7;
  const prev3 = d.slice(-6, -3).reduce((a, b) => a + b, 0) / 3;
  const mxDay = Math.max.apply(null, d);
  const firstDay = d[firstNz];
  const visits = typeof g.visits === "number" ? g.visits : 0;
  const fav = typeof g.favorites === "number" ? g.favorites : 0;
  const sess = typeof g.avg_session_min === "number" ? g.avg_session_min : 0;
  const age = typeof g.days_since_release === "number" ? g.days_since_release : 1;
  return [
    1, slope, residStd, lastDev, sFirst, sLast - sFirst,
    Math.log1p(last3), Math.log1p(last7),
    Math.log1p(age),
    fav / Math.max(1, visits), sess / 30,
    Math.log1p(visits),
    mxDay / Math.max(1, last3),
    n - 1 - d.lastIndexOf(mxDay),
    m / 14,
    slope * (1 - Math.min(1, residStd)),
    Math.log1p(last3) * (1 - Math.min(1, residStd)),
    Math.log1p(firstDay),
    Math.log1p(d[n - 1] / Math.max(1, firstDay)),
    Math.log1p(last3 / Math.max(1, prev3)),
  ];
}

function sigmoid(z) {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

function predictProb(x) {
  let z = 0;
  for (let j = 0; j < x.length; j++) z += ((x[j] - LOG_MU[j]) / LOG_SD[j]) * LOG_W[j];
  return sigmoid(z);
}

function predictRatio(x, need) {
  let s = 0;
  for (let j = 0; j < x.length; j++) s += x[j] * RIDGE_W[j];
  return Math.exp(s) / need;
}

// Week drift: last-7-days total visits over first-7-days total visits,
// for established games (>=25k visits) and for the whole platform.
function weekDrift(games) {
  let ef7 = 0, el7 = 0, f7 = 0, l7 = 0;
  for (const g of games) {
    const d = Array.isArray(g.daily_visits) ? g.daily_visits : [0];
    const first = d.slice(0, 7).reduce((a, b) => a + b, 0);
    const last = d.slice(-7).reduce((a, b) => a + b, 0);
    f7 += first; l7 += last;
    if ((typeof g.visits === "number" ? g.visits : 0) >= ELIGIBLE_MAX_VISITS) { ef7 += first; el7 += last; }
  }
  return { estab: el7 / Math.max(1, ef7), plat: l7 / Math.max(1, f7) };
}

function main() {
  const files = readdirSync(INPUT_DIR).filter((f) => f.endsWith(".in")).sort();
  if (files.length === 0) throw new Error("no .in file in " + INPUT_DIR);
  const file = files[0];
  const id = file.slice(0, -3);
  const snap = JSON.parse(readFileSync(join(INPUT_DIR, file), "utf8"));
  const games = Array.isArray(snap.games) ? snap.games : [];

  const scored = [];
  for (const g of games) {
    const visits = typeof g.visits === "number" ? g.visits : 0;
    if (visits >= ELIGIBLE_MAX_VISITS) continue;
    if (typeof g.id !== "string") continue;
    const x = features(g);
    const need = Math.max(1, BREAKOUT_VISITS - visits);
    scored.push({ id: g.id, p: predictProb(x), ratio: predictRatio(x, need) });
  }

  const drift = weekDrift(games);
  const maxRatio = scored.reduce((a, s) => Math.max(a, s.ratio), 0);
  const nothingWeek = maxRatio < GATE_MAX_RATIO && drift.estab < GATE_ESTAB_DRIFT && drift.plat < GATE_PLAT_DRIFT;

  let ranked = [];
  if (!nothingWeek && scored.length > 0) {
    const byP = [...scored].sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
    const byR = [...scored].sort((a, b) => b.ratio - a.ratio || (a.id < b.id ? -1 : 1));
    const rankP = new Map(byP.map((g, i) => [g.id, i]));
    const rankR = new Map(byR.map((g, i) => [g.id, i]));
    const order = [...scored].sort((a, b) => {
      const ca = ENSEMBLE_LOG_WEIGHT * rankP.get(a.id) + (1 - ENSEMBLE_LOG_WEIGHT) * rankR.get(a.id);
      const cb = ENSEMBLE_LOG_WEIGHT * rankP.get(b.id) + (1 - ENSEMBLE_LOG_WEIGHT) * rankR.get(b.id);
      return ca - cb || (a.id < b.id ? -1 : 1);
    });
    // Choose list length maximising the expected checker score.
    const expectedTotal = order.reduce((a, s) => a + s.p, 0);
    let bestK = 0;
    let bestE = Math.exp(-expectedTotal); // k = 0 scores 1 iff no breakout
    for (let k = 1; k <= Math.min(MAX_PICKS, order.length); k++) {
      let num = 0;
      for (let i = 0; i < k; i++) num += POS_W[i] * order[i].p;
      const denN = Math.max(k, Math.min(Math.round(expectedTotal), MAX_PICKS));
      let den = 0;
      for (let i = 0; i < denN; i++) den += POS_W[i];
      const e = num / den;
      if (e > bestE) { bestE = e; bestK = k; }
    }
    ranked = order.slice(0, bestK).map((s) => s.id);
  }

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id + ".out"), JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
