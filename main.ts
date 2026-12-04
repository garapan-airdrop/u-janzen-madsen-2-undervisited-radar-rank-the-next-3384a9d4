// Undervisited Radar — rank the Roblox games most likely to break out.
//
// Reads one snapshot per run from <input>/<id>.in and writes the ranked
// shortlist to <output>/<id>.out. Input/output directories come from
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, defaulting to /input and /output
// (the grader's mounts). Node.js standard library only; fully deterministic:
// no randomness, no network, no clocks, no environment reads beyond the two
// directory variables above.
//
// Method: an ensemble of two small models fitted on the kit's 12 practice
// snapshots (leave-one-snapshot-out: 10/12 pass the 0.4 bar; the two misses
// are the quiet weeks, the same two the first build missed):
//   - a logistic regression for P(breakout), and
//   - a ridge regression for log(visits 30 days out), turned into a
//     probability by a sigmoid centred on log(100k).
// Their average is recalibrated once (Platt scaling) and used both to rank
// and to size the list. A three-signal "nothing week" gate answers with an
// empty list when the whole snapshot looks dead; otherwise every game whose
// calibrated breakout probability clears 0.20 is listed, best first, at most
// ten.
//
// Features are computed from the 14 daily visit counts (oldest first), the
// game's totals, and its age. All numbers below are the fitted constants;
// see the fitting notes in the repository README for how they were derived.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const LN_100K = Math.log(100000);
const ELIGIBLE_MAX_VISITS = 25000;
const PICK_THRESHOLD = 0.2;
const MAX_PICKS = 10;
// Nothing-week gate: all three must fire at once.
const GATE_MAX_P = 0.38;
const GATE_FRAC_STRONG = 0.4;
const GATE_MED_SLOPE = 0.016;
const STRONG_SLOPE = 0.05;
// Ensemble + calibration (fitted on the practice set).
const W_LOGISTIC = 0.5;
const RIDGE_SCALE = 0.9;
const PLATT_A = 1.76;
const PLATT_B = 0.4;

// Feature standardisation (mean / sd over eligible games of the practice set).
const MU = [0.123526, 0.094447, 0.627506, 0.16176, 1.475452, 0.052467, 13.89871, 3.572775, 8.06029, 11.446982, 0.602581, 0.142685, 4.445359, 1.081104, 0.79814, 0.201506, 0.601462, 0.409529];
const SD = [0.204319, 0.308565, 0.6787, 1.106167, 2.421922, 0.029847, 7.748136, 1.581743, 1.31499, 0.071477, 1.511075, 0.178759, 1.429476, 1.931331, 0.631202, 0.545763, 1.713925, 0.173186];
// Logistic weights (standardised space) and intercept.
const LOG_W = [0.267266, 0.709466, -0.91455, 0.056902, 0.545963, 0.418095, 0.300807, -0.729669, 0.817505, 0.261517, 0.808308, 0.614176, 0.930843, -0.063205, -0.382265, 0.222325, -0.227749, 0.679163];
const LOG_B = -5.50859;
// Ridge weights (standardised space) and target mean.
const RIDGE_W = [0.234738, 0.288937, -0.459072, -0.363146, -0.093265, 0.046902, 0.058363, -0.152009, 0.956022, 0.071571, 0.653969, 0.446313, 0.432517, -0.089739, -0.09254, 0.217099, -0.051076, 0.149364];
const RIDGE_MEAN = 9.049839;

function sigmoid(z) {
  z = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-z));
}

function logit(p) {
  const c = Math.min(0.999, Math.max(0.001, p));
  return Math.log(c / (1 - c));
}

function meanOf(values) {
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

// ---------------------------------------------------------------------------
// Per-game features. `series` is daily_visits, oldest first (14 entries on
// hidden snapshots, 7 on the brief's example). Every value is a plain
// deterministic function of the game's own record.
// ---------------------------------------------------------------------------
function describeGame(game) {
  const d = game.daily_visits;
  const n = d.length;
  const logged = d.map((v) => Math.log(v + 1));
  const midT = (n - 1) / 2;
  const meanLog = meanOf(logged);
  let sumSqT = 0;
  let sumCross = 0;
  for (let i = 0; i < n; i++) {
    sumSqT += (i - midT) * (i - midT);
    sumCross += (i - midT) * (logged[i] - meanLog);
  }
  const slope = sumCross / sumSqT;
  const intercept = meanLog - slope * midT;
  let squaredResidual = 0;
  for (let i = 0; i < n; i++) {
    const residual = logged[i] - (intercept + slope * i);
    squaredResidual += residual * residual;
  }
  const spread = Math.sqrt(squaredResidual / Math.max(n - 2, 1));
  const last = d[n - 1];
  const recentMean = meanOf(d.slice(-3));
  const earlyMean = meanOf(d.slice(0, 3));
  const half = Math.floor(n / 2);
  const firstHalfMean = meanOf(d.slice(0, half));
  const secondHalfMean = meanOf(d.slice(half));
  const total = d.reduce((a, b) => a + b, 0);
  let zeroDays = 0;
  for (const v of d.slice(-7)) if (v === 0) zeroDays++;
  let upDays = 0;
  for (let i = 1; i < n; i++) if (d[i] > d[i - 1]) upDays++;
  const upFraction = upDays / Math.max(n - 1, 1);
  const last3Mean = meanOf(d.slice(-3));
  const prev3Mean = meanOf(d.slice(-6, -3));
  // Slope of the log series over the final five days only.
  const tail = logged.slice(-5);
  const tailMid = 2;
  const tailMean = meanOf(tail);
  let tailSq = 0;
  let tailCross = 0;
  for (let i = 0; i < 5; i++) {
    tailSq += (i - tailMid) * (i - tailMid);
    tailCross += (i - tailMid) * (tail[i] - tailMean);
  }
  const tailSlope = tailCross / tailSq;
  const maxDaily = Math.max(...d);
  return [
    slope,
    slope / (spread + 0.02),
    spread,
    Math.log(last + 1) - (intercept + slope * (n - 1)),
    Math.log(recentMean + 1) - Math.log(earlyMean + 1),
    game.favorites / Math.max(game.visits, 1),
    game.avg_session_min,
    Math.log(game.days_since_release),
    Math.log(game.visits + 1),
    Math.log(Math.max(100000 - game.visits, 1)),
    zeroDays,
    last / Math.max(total, 1),
    Math.log(meanOf(d) + 1),
    Math.log((secondHalfMean + 1) / (firstHalfMean + 1)),
    Math.log((maxDaily + 1) / (meanOf(d) + 1)),
    tailSlope,
    Math.log((last3Mean + 1) / (prev3Mean + 1)),
    upFraction,
  ];
}

// ---------------------------------------------------------------------------
// Scoring: standardise, run both models, blend, recalibrate.
// ---------------------------------------------------------------------------
function scoreGame(game) {
  const raw = describeGame(game);
  let zLog = LOG_B;
  let zRidge = RIDGE_MEAN;
  for (let j = 0; j < raw.length; j++) {
    const standardised = (raw[j] - MU[j]) / SD[j];
    zLog += LOG_W[j] * standardised;
    zRidge += RIDGE_W[j] * standardised;
  }
  const pLogistic = sigmoid(zLog);
  const pRidge = sigmoid((zRidge - LN_100K) / RIDGE_SCALE);
  const blended = W_LOGISTIC * pLogistic + (1 - W_LOGISTIC) * pRidge;
  const calibrated = sigmoid(PLATT_A * logit(blended) + PLATT_B);
  return { probability: calibrated, slope: raw[0] };
}

// ---------------------------------------------------------------------------
// One snapshot: rank, gate, size the list.
// ---------------------------------------------------------------------------
function decideSnapshot(snapshot) {
  const eligible = snapshot.games.filter((g) => g.visits < ELIGIBLE_MAX_VISITS);
  if (eligible.length === 0) return [];
  const scored = eligible.map((g) => {
    const scoredGame = scoreGame(g);
    return { id: g.id, probability: scoredGame.probability, slope: scoredGame.slope };
  });
  scored.sort((a, b) => (b.probability - a.probability) || (a.id < b.id ? -1 : 1));
  // Nothing-week gate: a dead snapshot shows all three at once — no strong
  // candidate on top, few games growing at all, and a flat median trend.
  const slopes = scored.map((s) => s.slope).sort((a, b) => a - b);
  const medianSlope = slopes[Math.floor(slopes.length / 2)];
  const strongCount = scored.filter((s) => s.slope > STRONG_SLOPE).length;
  const fracStrong = strongCount / scored.length;
  const topProbability = scored[0].probability;
  if (topProbability < GATE_MAX_P && fracStrong < GATE_FRAC_STRONG && medianSlope < GATE_MED_SLOPE) {
    return [];
  }
  return scored
    .filter((s) => s.probability >= PICK_THRESHOLD)
    .slice(0, MAX_PICKS)
    .map((s) => s.id);
}

// ---------------------------------------------------------------------------
// Driver: every *.in file in the input directory becomes an *.out file.
// ---------------------------------------------------------------------------
function main() {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  const inputs = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
  for (const file of inputs) {
    const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
    const ranked = decideSnapshot(snapshot);
    const outName = file.slice(0, -'.in'.length) + '.out';
    writeFileSync(join(OUTPUT_DIR, outName), JSON.stringify({ ranked }) + '\n', 'utf8');
  }
}

main();
