// Undervisited Radar — rank the Roblox games most likely to pass 100,000 visits
// within 30 days. Reads one snapshot (/input/<id>.in, or argv[2]) and writes a
// ranked shortlist of at most 10 eligible game ids (< 25,000 visits) to
// /output/<id>.out (or argv[3]). Node.js 22, standard library only, no network,
// deterministic: the same input always produces the same bytes.
//
// Model: an ensemble of two linear models fitted on the 12 public practice
// snapshots. Each eligible game is described by 18 features of its 14-day
// visit history, favorites, session length and age. A ridge regression first
// predicts log(future 30-day visits); that prediction is appended as a 19th
// feature and a logistic regression (IRLS) turns the 19 features into a
// breakout probability. Games are ranked by that probability, likeliest first.
import { readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { join, basename } from "node:path";

// --- fitted constants (12 public practice snapshots, see README) ---
const MU = [8.060291, 0.052467, 1.389871, 3.651685, 0.906232, 0.486573, 0.142304, 0.205437, 0.777017, 0.080132, 0.911154, 0.147742, 0.632627, 4.727516, 6.543975, -0.721317, 7.052963, -0.153411];
const SD = [1.31499, 0.029847, 0.774814, 1.480906, 1.590528, 1.401447, 0.178069, 0.182625, 0.646492, 0.132111, 1.768784, 0.287697, 0.215339, 1.571009, 1.539383, 0.765757, 1.471542, 1.54158];
const RIDGE_W = [0.105237, 0.058784, 0.071223, -0.315951, -0.023413, 0.117706, 0.955208, 0.023224, 0.042702, 0.845569, -0.366025, 0.003816, 0.353011, -0.019427, 0.593448, 1.418969, 0.635152, 0.059034];
const RIDGE_B = 8.025366;
const MU2 = [0, -0.001008, -0.000734, 0, 0, -0.00115, -0.017535, -0.007134, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8.008203];
const SD2 = [1, 0.995661, 0.996752, 1, 1, 0.995182, 0.919587, 0.969835, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.554396];
const LOG_W = [-3.733157, -2.016344, -2.547939, 12.814103, 0.902507, -4.622421, -33.345337, 0.111475, -1.880911, -15.193227, 14.550017, -1.70809, -11.113608, -5.252358, -72.537553, -46.284871, 28.661107, -5.292081, 64.976399];
const LOG_B = -7.711656;
// Platt calibration of the logistic logit, fitted on leave-one-snapshot-out
// predictions of the 12 practice snapshots.
const PLATT_A = 0.864378;
const PLATT_B = -0.051919;
// Nothing-week gate threshold (see platformGrowth below) and the minimum
// calibrated score a game needs to make the shortlist.
const GATE_THR = -0.05;
const SCORE_THR = 0.2;

function clip(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}
function sigmoid(z) {
  return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
}
function median(values) {
  const v = [...values].sort((a, b) => a - b);
  return v.length ? v[Math.floor(v.length / 2)] : 0;
}

// 18 features of one game's 14-day history. medLogLast7 is the snapshot's
// median log second-half volume over eligible games (a week-type anchor, so a
// game's recent volume is judged against its own week's level).
function features(g, medLogLast7) {
  const d = g.daily_visits;
  const n = d.length;
  const s = d.reduce((a, b) => a + b, 0);
  const half = Math.floor(n / 2);
  const first = d.slice(0, half).reduce((a, b) => a + b, 0);
  const second = d.slice(half).reduce((a, b) => a + b, 0);
  const last3 = d.slice(-3).reduce((a, b) => a + b, 0);
  const prev3 = d.slice(-6, -3).reduce((a, b) => a + b, 0);
  const mid3 = d.slice(4, 7).reduce((a, b) => a + b, 0);
  const last1 = d[n - 1];
  const mx = Math.max(...d);
  const mean = s / n;
  const tm = (n - 1) / 2;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - tm) * (d[i] - mean);
    den += (i - tm) * (i - tm);
  }
  const slope = den ? num / den : 0;
  const sd = Math.sqrt(d.reduce((a, b) => a + (b - mean) * (b - mean), 0) / n);
  const zeros = d.filter((x) => x === 0).length;
  const l1p = (x) => Math.log1p(Math.max(x, 0));
  return [
    l1p(g.visits), // 0 log total visits
    g.favorites / Math.max(g.visits, 1), // 1 favorite rate
    g.avg_session_min / 10, // 2 session length
    l1p(g.days_since_release), // 3 log age
    Math.log((second + 20) / (first + 20)), // 4 half-to-half log growth
    Math.log((last3 + 10) / (prev3 + 10)), // 5 last-3-days log growth
    last1 / (s + 1), // 6 last-day share
    mx / (s + 1), // 7 biggest-day share
    Math.log(mx / (mean + 1)), // 8 log spike ratio
    clip(slope / (mean + 1), -3, 3), // 9 trend slope
    Math.log((last3 + 10) / (mid3 + 10)), // 10 acceleration
    zeros / n, // 11 zero-day share
    second / (s + 1), // 12 second-half share
    l1p(last1), // 13 log last day
    l1p(second), // 14 log second-half volume
    -(sd / (mean + 1)), // 15 stability (negative variation)
    l1p(s), // 16 log 14-day volume
    l1p(second) - medLogLast7, // 17 recent volume vs the week's median
  ];
}

// Breakout probability of one eligible game: standardize the 18 features,
// ridge-predict log future-30-day visits, append that prediction, standardize
// the 19, apply the logistic regression, and Platt-calibrate the logit so the
// score is a probability a 0.20 threshold can be read against.
function breakoutProbability(g, medLogLast7) {
  const xs = features(g, medLogLast7).map((v, j) => clip((v - MU[j]) / SD[j], -4, 4));
  let ridge = RIDGE_B;
  for (let j = 0; j < 18; j++) ridge += RIDGE_W[j] * xs[j];
  const x2 = [...xs, ridge].map((v, j) => clip((v - MU2[j]) / SD2[j], -4, 4));
  let logit = LOG_B;
  for (let j = 0; j < 19; j++) logit += LOG_W[j] * x2[j];
  return sigmoid(PLATT_A * logit + PLATT_B);
}

// Platform-growth gate ("nothing week"): the median half-to-half growth over
// ALL games in the snapshot. On the practice weeks where nothing broke out
// this sits at -0.09..-0.08, while every week with breakouts sits at -0.03 or
// above — so a value below GATE_THR means no breakout is coming and the only
// scoring answer is an empty list (an empty list scores 1 on such a week,
// any pick scores 0).
function platformGrowth(snapshot) {
  const grows = snapshot.games.map((g) => {
    const d = g.daily_visits;
    const half = Math.floor(d.length / 2);
    const first = d.slice(0, half).reduce((a, b) => a + b, 0);
    const second = d.slice(half).reduce((a, b) => a + b, 0);
    return (second - first) / (first + 50);
  });
  return median(grows);
}

function main() {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let inFile = process.argv[2];
  let outFile = process.argv[3];
  if (!inFile) {
    const names = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
    if (names.length === 0) {
      process.stderr.write("no .in file in " + inDir + "\n");
      process.exit(1);
    }
    inFile = join(inDir, names[0]);
  }
  const id = basename(inFile).replace(/\.in$/, "");
  if (!outFile) outFile = join(outDir, id + ".out");
  const snapshot = JSON.parse(readFileSync(inFile, "utf8"));
  const eligible = snapshot.games.filter((g) => g.visits < 25000);
  const medLogLast7 = median(
    eligible.map((g) =>
      Math.log1p(
        g.daily_visits
          .slice(Math.floor(g.daily_visits.length / 2))
          .reduce((a, b) => a + b, 0),
      ),
    ),
  );
  // Nothing week: no breakout is coming, so the empty list is the only
  // answer that scores (any pick scores 0 on such a week). Otherwise keep
  // only games whose calibrated breakout probability clears SCORE_THR, best
  // first, at most 10: extra picks past the number of breakouts only dilute
  // the checker score, so the list is sized by the threshold, not filled.
  let ranked = [];
  if (platformGrowth(snapshot) >= GATE_THR) {
    ranked = eligible
      .map((g) => ({ id: g.id, p: breakoutProbability(g, medLogLast7) }))
      .filter((r) => r.p >= SCORE_THR)
      .sort((a, b) => b.p - a.p)
      .slice(0, 10)
      .map((r) => r.id);
  }
  mkdirSync(outDir, { recursive: true });
  writeFileSync(outFile, JSON.stringify({ ranked }) + "\n");
}

main();
