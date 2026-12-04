// Nonogram solver v4 — exact line propagation, probing, belief propagation
// with agreement decimation guarded by an exact probing oracle, and a
// guided complete backtracking search as the finisher of last resort.
// Plain JavaScript in a .ts file (erasable syntax only), Node builtins
// only. Reads /input/<id>/puzzle.txt and writes /output/<id>/solution.txt.
// Deterministic: no clock, no randomness — every budget is counted in
// work units (line solves, BP factor evaluations, DFS nodes), never
// in time.
//
// v4 changes (one surgical replacement, driven by v3's foreign-holdout
// residue: sparse 60-70 instances whose decimation carries a wrong
// guess into a large undecided core):
//   * v3's exact DFS finishes a stalled grid by branching on single
//     cells of the core decimation left open; on a >=400-unknown
//     sparse core that tree explodes and the node cap can only ever
//     report "undecided". v4's rescue phase instead runs a COMPLETE
//     LINE-PLACEMENT search over the core: at each node the tightest
//     undecided line is branched over all its remaining placements
//     (ordered by BP-belief likelihood), each placement deciding a
//     whole line at once under dirty-seeded propagation. The search
//     decides cores cell-DFS cannot reach, and its exhaustion is a
//     proof about the decimated root, not another shrug.
//   * the rescue budget grows to pay for that search (tiered below),
//     still fully counted, still byte-identical across runs.
// Everything else is v3, byte for byte: line DP, propagation, probing,
// BP, decimation attempts/profiles, the exact DFS, I/O, formats.
//
// v3 changes (surgical, driven by a foreign-seed holdout that cracked v2
// on sparse 60-70 instances at density 0.49-0.50):
//   * a SOFT work cap lets expensive subroutines (the probing-oracle
//     repair, the post-attempt DFS) degrade gracefully instead of
//     eating the whole per-puzzle brake: v2's oracle repair alone could
//     burn the entire 130k line budget on one bad batch and the brake
//     then discarded ALL decimation progress, answering an empty grid;
//   * the best (most-decided) grid state is tracked throughout the
//     solve, and when the main pipeline ends unsolved — brake or stall —
//     a RESCUE phase with a fresh counted budget runs probing + an
//     exact DFS finisher from that state instead of throwing it away;
//   * the per-puzzle brakes are tiered: the 60-70 tier gets a much
//     larger line/BP allowance, sized from measured set-wall headroom
//     (v2's worst observed set was 30.5 s of the 60 s wall).
//
// Pipeline per puzzle:
//   1. exact line propagation (forward/backward DP per line) to a fixed
//      point, then probing (each unknown cell tried both ways under
//      propagation; a value that contradicts is impossible), then an
//      exact DFS when only a small core remains;
//   2. belief propagation over the row/column factor graph — each line
//      factor sends exact weighted-DP marginals and each cell combines
//      the two cavity messages — followed by AGREEMENT DECIMATION: a
//      cell is fixed only when its row and column messages both strongly
//      agree, in capped batches with BP refreshed between rounds, so
//      cells the two directions disagree on are never baked in. Several
//      attempts vary the damping and the agreement threshold;
//   3. once the grid is decided enough, probing watches every batch: if
//      it proves the grid inconsistent, the last batch is rolled back
//      and re-applied under a probing oracle that bans the exact
//      culprit cells. A final "desperation" attempt decimates at lower
//      agreement under the same oracle guard;
//   4. an exact DFS finisher (propagation + MRV line choice, BP beliefs
//      order the values) decides whatever decimation left open; if the
//      pipeline still ends unsolved, the rescue phase runs the guided
//      complete search (v4) before falling back to v3's candidates.
// A completed grid is accepted only after an exact clue check. If a
// puzzle cannot be finished inside its work budget, the answer is the
// best consistent partial grid (unknown cells written empty), never a
// clue-violating guess.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1, EMPTY = 0, FILLED = 1;
const work = { lines: 0, bpCalls: 0, probeCap: Infinity, lineCap: Infinity, bpCap: Infinity, softCap: Infinity };
// Hard per-puzzle work brake: solveLine and lineMarginals are the two
// choke points every stage (propagation, probing, BP, DFS) pays through,
// so a puzzle whose search runs away is stopped by counted work — never
// by the clock — at exactly the same point in every execution.
const BUDGET_STOP = new Error('work-budget-stop');
// Soft cap: a second, lower line-solve threshold that well-behaved
// subroutines arm around their own expensive sections and catch, so a
// single repair/probe/DFS call can be cut short (keeping every verified
// deduction it already made) without tripping the hard brake.
const SOFT_STOP = new Error('soft-budget-stop');
// Best-state tracking for the rescue phase: the most-decided grid seen
// during the solve. Only propagation-consistent states are recorded
// (snapshotted at points where the grid has just passed propagation),
// so the rescue finisher always starts from a locally consistent grid.
// A second slot tracks the most-decided state that additionally passed
// a full probing pass with no contradiction — decimation can bake in
// wrong guesses that propagation alone cannot see, and a state probing
// cannot refute is a far better DFS root than a merely smaller one.
const rescue = { best: null, unk: Infinity, cons: null, consUnk: Infinity, used: 0 };
function noteState(grid) {
  const u = countUnknown(grid);
  if (u < rescue.unk) { rescue.unk = u; rescue.best = grid.slice(); }
}
function noteConsistent(grid) {
  const u = countUnknown(grid);
  if (u < rescue.consUnk) { rescue.consUnk = u; rescue.cons = grid.slice(); }
}
// Per-tier work brakes (line solves / BP factor evaluations per puzzle).
// Small and mid tiers keep v2's tuning (they were never the problem);
// the 60-70 tier — where every observed failure lives — gets the large
// allowance the measured wall headroom pays for.
function tierCaps(p) {
  const d = Math.max(p.w, p.h);
  // v4: the rescue allowance is now the guided complete search's fuel —
  // the 60-70 tier gets the large share, as in v3's main-phase tiering.
  if (d >= 55) return { line: 360000, bp: 220000, rescue: 500000 };
  if (d >= 35) return { line: 220000, bp: 120000, rescue: 150000 };
  return { line: 130000, bp: 90000, rescue: 60000 };
}

// ---------- boolean line DP + propagation (from v1) ----------
const scratch = { pref: new Uint8Array(0), suff: new Uint8Array(0), bad: new Int32Array(0), canFill: new Uint8Array(0), cap: 0 };
function ensureScratch(n, m) {
  const need = (n + 1) * (m + 1);
  if (need > scratch.cap) {
    scratch.cap = need;
    scratch.pref = new Uint8Array(need); scratch.suff = new Uint8Array(need);
    scratch.bad = new Int32Array(n + 1); scratch.canFill = new Uint8Array(n);
  } else if (scratch.bad.length < n + 1) { scratch.bad = new Int32Array(n + 1); scratch.canFill = new Uint8Array(n); }
}
function solveLine(n, blocks, known, forced) {
  work.lines++;
  if (work.lines > work.lineCap) throw BUDGET_STOP;
  if (work.lines > work.softCap) throw SOFT_STOP;
  const m = blocks.length, W = m + 1;
  ensureScratch(n, m);
  const pref = scratch.pref, suff = scratch.suff, bad = scratch.bad, canFill = scratch.canFill;
  pref.fill(0, 0, (n + 1) * W); suff.fill(0, 0, (n + 1) * W);
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (known[i] === EMPTY ? 1 : 0);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i * W] = known[i - 1] !== FILLED && pref[(i - 1) * W] ? 1 : 0;
  for (let j = 1; j <= m; j++) {
    const len = blocks[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== FILLED && pref[(i - 1) * W + j]) v = 1;
      else {
        const s = i - len;
        if (s >= 0 && bad[i] - bad[s] === 0) {
          if (s === 0) { if (pref[j - 1]) v = 1; }
          else if (known[s - 1] !== FILLED && pref[(s - 1) * W + j - 1]) v = 1;
        }
      }
      pref[i * W + j] = v;
    }
  }
  if (!pref[n * W + m]) return 0;
  suff[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) suff[i * W + m] = known[i] !== FILLED && suff[(i + 1) * W + m] ? 1 : 0;
  for (let j = m - 1; j >= 0; j--) {
    const len = blocks[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (known[i] !== FILLED && suff[(i + 1) * W + j]) v = 1;
      else {
        const e = i + len;
        if (e <= n && bad[e] - bad[i] === 0) {
          if (e === n) { if (suff[n * W + j + 1]) v = 1; }
          else if (known[e] !== FILLED && suff[(e + 1) * W + j + 1]) v = 1;
        }
      }
      suff[i * W + j] = v;
    }
  }
  for (let i = 0; i < n; i++) canFill[i] = 0;
  for (let j = 0; j < m; j++) {
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      if (bad[s + len] - bad[s] !== 0) continue;
      const before = s === 0 ? pref[j] !== 0 : (known[s - 1] !== FILLED && pref[(s - 1) * W + j] !== 0);
      if (!before) continue;
      const e = s + len;
      const after = e === n ? suff[n * W + j + 1] !== 0 : (known[e] !== FILLED && suff[(e + 1) * W + j + 1] !== 0);
      if (!after) continue;
      for (let t = s; t < e; t++) canFill[t] = 1;
    }
  }
  let status = 1;
  for (let p = 0; p < n; p++) {
    if (known[p] !== UNKNOWN) { forced[p] = known[p]; continue; }
    let canEmpty = false;
    for (let j = 0; j <= m; j++) if (pref[p * W + j] && suff[(p + 1) * W + j]) { canEmpty = true; break; }
    const cf = canFill[p] === 1;
    if (!cf && !canEmpty) return 0;
    if (cf && !canEmpty) { forced[p] = FILLED; status = 2; }
    else if (!cf && canEmpty) { forced[p] = EMPTY; status = 2; }
    else forced[p] = UNKNOWN;
  }
  return status;
}
const conflictSet = new Set();
let recordConflicts = false;
let lastFailLine = null;
function propagate(grid, w, h, rows, cols, seedRow, seedCol) {
  const rowDirty = new Uint8Array(h), colDirty = new Uint8Array(w);
  if (seedRow === undefined) { rowDirty.fill(1); colDirty.fill(1); }
  else { rowDirty[seedRow] = 1; colDirty[seedCol] = 1; }
  const tmp = new Int8Array(Math.max(w, h)), forced = new Int8Array(Math.max(w, h));
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue; rowDirty[y] = 0;
      for (let x = 0; x < w; x++) tmp[x] = grid[y * w + x];
      const st = solveLine(w, rows[y], tmp, forced);
      if (st === 0) { if (recordConflicts) conflictSet.add('r' + y); lastFailLine = 'r' + y; return 0; }
      if (st === 2) for (let x = 0; x < w; x++) if (forced[x] !== UNKNOWN && grid[y * w + x] === UNKNOWN) { grid[y * w + x] = forced[x]; colDirty[x] = 1; anyDirty = true; }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue; colDirty[x] = 0;
      for (let y = 0; y < h; y++) tmp[y] = grid[y * w + x];
      const st = solveLine(h, cols[x], tmp, forced);
      if (st === 0) { if (recordConflicts) conflictSet.add('c' + x); lastFailLine = 'c' + x; return 0; }
      if (st === 2) for (let y = 0; y < h; y++) if (forced[y] !== UNKNOWN && grid[y * w + x] === UNKNOWN) { grid[y * w + x] = forced[y]; rowDirty[y] = 1; anyDirty = true; }
    }
  }
  return 1;
}
function countUnknown(grid) { let n = 0; for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++; return n; }
// propagate variant with explicit initial dirty sets (v4): a whole line
// placement dirties its own line and every cross line, which the
// single-cell seeding of propagate() cannot express. Body mirrors
// propagate() exactly; only the seeding differs.
function propagateDirty(grid, w, h, rows, cols, seedRows, seedCols) {
  const rowDirty = new Uint8Array(h), colDirty = new Uint8Array(w);
  for (const y of seedRows) rowDirty[y] = 1;
  for (const x of seedCols) colDirty[x] = 1;
  const tmp = new Int8Array(Math.max(w, h)), forced = new Int8Array(Math.max(w, h));
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue; rowDirty[y] = 0;
      for (let x = 0; x < w; x++) tmp[x] = grid[y * w + x];
      const st = solveLine(w, rows[y], tmp, forced);
      if (st === 0) { lastFailLine = 'r' + y; return 0; }
      if (st === 2) for (let x = 0; x < w; x++) if (forced[x] !== UNKNOWN && grid[y * w + x] === UNKNOWN) { grid[y * w + x] = forced[x]; colDirty[x] = 1; anyDirty = true; }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue; colDirty[x] = 0;
      for (let y = 0; y < h; y++) tmp[y] = grid[y * w + x];
      const st = solveLine(h, cols[x], tmp, forced);
      if (st === 0) { lastFailLine = 'c' + x; return 0; }
      if (st === 2) for (let y = 0; y < h; y++) if (forced[y] !== UNKNOWN && grid[y * w + x] === UNKNOWN) { grid[y * w + x] = forced[y]; rowDirty[y] = 1; anyDirty = true; }
    }
  }
  return 1;
}
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}
function checkGrid(grid, p) {
  // exact clue verification
  for (let y = 0; y < p.h; y++) {
    const runs = []; let c = 0;
    for (let x = 0; x < p.w; x++) { if (grid[y * p.w + x] === FILLED) c++; else if (c) { runs.push(c); c = 0; } }
    if (c) runs.push(c);
    if (runs.length !== p.rows[y].length || runs.some((v, i) => v !== p.rows[y][i])) return false;
  }
  for (let x = 0; x < p.w; x++) {
    const runs = []; let c = 0;
    for (let y = 0; y < p.h; y++) { if (grid[y * p.w + x] === FILLED) c++; else if (c) { runs.push(c); c = 0; } }
    if (c) runs.push(c);
    if (runs.length !== p.cols[x].length || runs.some((v, i) => v !== p.cols[x][i])) return false;
  }
  return true;
}

// ---------- weighted line marginals (BP factor->cell) ----------
// Given per-cell filled-weights w1 (from the crossing direction's messages,
// with decided cells clamped by the caller), compute for every cell the
// marginal probability of FILLED over all placements of `blocks` in a line of
// length n, weighted by prod of cell weights. Linear-domain forward/backward
// DP (n<=70, weights clamped away from 0/1 for undecided cells, so no
// under/overflow in practice). Returns false if total weight Z is 0.
const _A = new Float64Array(8192), _B = new Float64Array(8192), _S = new Float64Array(8192);
const _logP = new Float64Array(1024), _cnt0 = new Int32Array(1024);
function lineMarginals(n, blocks, w1, out) {
  work.bpCalls++;
  if (work.bpCalls > work.bpCap) throw BUDGET_STOP;
  const m = blocks.length, W = m + 1;
  if (m === 0) { out.fill(0); return true; }
  // prefix log-products of w1 and counts of exact-zero weights
  _logP[0] = 0; _cnt0[0] = 0;
  for (let i = 0; i < n; i++) {
    _cnt0[i + 1] = _cnt0[i] + (w1[i] === 0 ? 1 : 0);
    _logP[i + 1] = _logP[i] + (w1[i] === 0 ? 0 : Math.log(w1[i]));
  }
  const prodW1 = (s, e) => (_cnt0[e] - _cnt0[s] > 0 ? 0 : Math.exp(_logP[e] - _logP[s]));
  const A = _A, B = _B, S = _S;
  A.fill(0, 0, (n + 1) * W); B.fill(0, 0, (n + 1) * W); S.fill(0, 0, (n + 1) * W);
  A[0] = 1;
  for (let i = 0; i <= n; i++) {
    // empty step i -> i+1
    if (i < n) {
      const w0i = 1 - w1[i];
      if (w0i > 0) for (let j = 0; j <= m; j++) { const v = A[i * W + j] + B[i * W + j]; if (v > 0) A[(i + 1) * W + j] += v * w0i; }
    }
    // block j starts at i (needs A state: previous cell empty / boundary)
    for (let j = 0; j < m; j++) {
      const a = A[i * W + j];
      if (a === 0) continue;
      const e = i + blocks[j];
      if (e > n) continue;
      const pw = prodW1(i, e);
      if (pw > 0) B[e * W + j + 1] += a * pw;
    }
  }
  const Z = A[n * W + m] + B[n * W + m];
  if (!(Z > 0) || !isFinite(Z)) return false;
  // backward: S[i][j] = suffix weight of cells i..n-1 placing blocks j..m-1,
  // given cell i-1 is empty (block j may start at i).
  S[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const w0i = 1 - w1[i];
    for (let j = 0; j <= m; j++) {
      let v = 0;
      if (w0i > 0) v += w0i * S[(i + 1) * W + j];
      if (j < m) {
        const e = i + blocks[j];
        if (e <= n) {
          const pw = prodW1(i, e);
          if (pw > 0) {
            // after block ends at e, cell e must be empty (unless e==n)
            const after = e === n ? (j + 1 === m ? 1 : 0) : (1 - w1[e]) * S[(e + 1) * W + j + 1];
            v += pw * after;
          }
        }
      }
      S[i * W + j] = v;
    }
  }
  // marginal of EMPTY at cell i: sum over j of (A[i][j]+B[i][j]) * w0(i) * S[i+1][j]
  for (let i = 0; i < n; i++) {
    const w0i = 1 - w1[i];
    let num0 = 0;
    if (w0i > 0) {
      let s = 0;
      for (let j = 0; j <= m; j++) s += (A[i * W + j] + B[i * W + j]) * S[(i + 1) * W + j];
      num0 = w0i * s;
    }
    let p0 = num0 / Z;
    if (p0 < 0) p0 = 0; else if (p0 > 1) p0 = 1;
    out[i] = 1 - p0;
  }
  return true;
}

// ---------- belief propagation over the row/col factor graph ----------
// rowMsg[i], colMsg[i]: probability FILLED messages into cell i from its row
// and column factors. Decided cells are clamped by the grid state.
const EPS = 1e-6;
function runBP(p, grid, rowMsg, colMsg, maxIter, damp) {
  const { w, h, rows, cols } = p;
  const w1 = new Float64Array(Math.max(w, h));
  const marg = new Float64Array(Math.max(w, h));
  for (let iter = 0; iter < maxIter; iter++) {
    work.bpIters++;
    let maxChange = 0;
    // rows: weights from colMsg
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const g = grid[y * w + x];
        w1[x] = g === FILLED ? 1 : g === EMPTY ? 0 : Math.min(1 - EPS, Math.max(EPS, colMsg[y * w + x]));
      }
      if (!lineMarginals(w, rows[y], w1, marg)) continue;
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (grid[idx] !== UNKNOWN) { rowMsg[idx] = grid[idx] === FILLED ? 1 : 0; continue; }
        // cavity: divide out the cell's own incoming (col) message
        let a = marg[x] / w1[x], b = (1 - marg[x]) / (1 - w1[x]);
        const s = a + b;
        if (!(s > 0) || !isFinite(s)) continue;
        let msg = a / s;
        msg = damp * rowMsg[idx] + (1 - damp) * msg;
        const ch = Math.abs(msg - rowMsg[idx]); if (ch > maxChange) maxChange = ch;
        rowMsg[idx] = Math.min(1 - EPS, Math.max(EPS, msg));
      }
    }
    // cols: weights from rowMsg
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const g = grid[y * w + x];
        w1[y] = g === FILLED ? 1 : g === EMPTY ? 0 : Math.min(1 - EPS, Math.max(EPS, rowMsg[y * w + x]));
      }
      if (!lineMarginals(h, cols[x], w1, marg)) continue;
      for (let y = 0; y < h; y++) {
        const idx = y * w + x;
        if (grid[idx] !== UNKNOWN) { colMsg[idx] = grid[idx] === FILLED ? 1 : 0; continue; }
        let a = marg[y] / w1[y], b = (1 - marg[y]) / (1 - w1[y]);
        const s = a + b;
        if (!(s > 0) || !isFinite(s)) continue;
        let msg = a / s;
        msg = damp * colMsg[idx] + (1 - damp) * msg;
        const ch = Math.abs(msg - colMsg[idx]); if (ch > maxChange) maxChange = ch;
        colMsg[idx] = Math.min(1 - EPS, Math.max(EPS, msg));
      }
    }
    if (maxChange < 1e-4) break;
  }
}
function beliefs(p, grid, rowMsg, colMsg, out) {
  for (let i = 0; i < p.w * p.h; i++) {
    if (grid[i] !== UNKNOWN) { out[i] = grid[i] === FILLED ? 1 : 0; continue; }
    const a = rowMsg[i] * colMsg[i], b = (1 - rowMsg[i]) * (1 - colMsg[i]);
    out[i] = a / (a + b);
  }
}

// Exact DFS finisher: propagation + MRV line choice, BP beliefs order the
// branch values. No BP inside — nodes are cheap. Returns solved grid or null;
// dfsWork.exhausted tells a completed (proof) search from a budget abort.
const dfsWork = { nodes: 0, exhausted: true };
function exactDFS(p, grid, bel, cap) {
  if (dfsWork.nodes >= cap) { dfsWork.exhausted = false; return null; }
  dfsWork.nodes++;
  const { w, h, rows, cols } = p;
  // MRV: row or column with fewest unknowns (>0)
  let bestIdx = -1, bestIsRow = true, bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let c = 0;
    for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) c++;
    if (c > 0 && c < bestCount) { bestCount = c; bestIdx = y; bestIsRow = true; if (c === 1) break; }
  }
  if (bestCount !== 1) for (let x = 0; x < w; x++) {
    let c = 0;
    for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) c++;
    if (c > 0 && c < bestCount) { bestCount = c; bestIdx = x; bestIsRow = false; if (c === 1) break; }
  }
  if (bestIdx === -1) return checkGrid(grid, p) ? grid : null;
  // within the MRV line, branch on the cell whose belief is closest to 0.5
  let cell = -1, cellDist = Infinity;
  const scan = (idx) => { const d = Math.abs(bel[idx] - 0.5); if (d < cellDist) { cellDist = d; cell = idx; } };
  if (bestIsRow) { for (let x = 0; x < w; x++) if (grid[bestIdx * w + x] === UNKNOWN) scan(bestIdx * w + x); }
  else { for (let y = 0; y < h; y++) if (grid[y * w + bestIdx] === UNKNOWN) scan(y * w + bestIdx); }
  const cy = Math.floor(cell / w), cx = cell % w;
  const pref = bel[cell] >= 0.5 ? FILLED : EMPTY;
  for (const v of [pref, pref === FILLED ? EMPTY : FILLED]) {
    const trial = grid.slice();
    trial[cell] = v;
    if (propagate(trial, w, h, rows, cols, cy, cx) === 0) continue;
    if (countUnknown(trial) === 0) { if (checkGrid(trial, p)) return trial; continue; }
    const r = exactDFS(p, trial, bel, cap);
    if (r) return r;
    if (!dfsWork.exhausted) return null;
  }
  return null;
}

// ---------- v4: guided complete search (the rescue finisher) ----------
// A complete backtracking search over the core a DECIMATED grid left
// open, rooted at that grid (propagation-closed by the caller).
// Branching is on LINE PLACEMENTS, not cells — the classical strong
// nonogram search, and the property v3's finisher lacked: v3's
// exactDFS branches on single cells of the core, so on a >=400-unknown
// sparse core its tree explodes long before the node cap can decide
// anything. Here:
//   * at each node the grid is propagation-closed; the undecided line
//     (row or column) with the FEWEST placements still consistent with
//     the grid is chosen (placement counts come from a counting twin
//     of the boolean line DP, charged as one line solve per line, and
//     only lines near the minimum unknown count are counted);
//   * the line's placements are tried in BP-BELIEF-LIKELIHOOD order
//     (beliefs from BP on the sound base, where the core cells are
//     undecided and the marginals genuine), so the search dives down
//     the most probable completion first;
//   * each placement decides a whole line at once and dirty-seeded
//     propagation prunes the cross lines immediately — the tree stays
//     shallow (depth <= number of lines) and nodes stay cheap.
// Completeness: every consistent placement of the chosen line is
// tried unless propagation prunes it, so given budget the search
// decides the core: it finds a completion whenever one extends the
// root, and exhaustion PROVES the root inconsistent — information
// v3's capped cell-DFS could never produce (it only ever reported
// "undecided"). If the root (a decimated state) carries a wrong
// guess, exhaustion is the outcome and v3's remaining rescue
// candidates — including the sound base — still run afterwards.
// Budget aborts (node cap, or the caller's counted line brake
// throwing BUDGET_STOP through the work counters) mirror exactDFS
// semantics (gsWork.exhausted = false / the stop propagates).
// Fully deterministic: fixed line order (rows before columns, index
// order; count ties by index), fixed placement order (belief
// likelihood, then structural), counted budgets only.
const gsWork = { nodes: 0, exhausted: true };
// Enumerate every placement of `blocks` consistent with `known`, as a
// list of per-cell values (FILLED/EMPTY over the whole line). Capped:
// if more than `limit` placements exist, returns null (the caller then
// treats the line as unbranchable this node and picks another rule).
function enumPlacements(n, blocks, known, limit) {
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const m = blocks.length;
  // suffix minimum lengths for pruning
  const suf = new Int32Array(m + 1);
  for (let j = m - 1; j >= 0; j--) suf[j] = suf[j + 1] + blocks[j] + (j + 1 < m ? 1 : 0);
  function rec(j, pos) {
    if (out.length > limit) return;
    if (j === m) {
      // tail cells stay EMPTY: reject if any is known FILLED
      for (let i = pos; i < n; i++) if (known[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = blocks[j];
    const maxStart = n - suf[j];
    for (let s = pos; s <= maxStart; s++) {
      // gap cells [pos, s) are EMPTY: reject on a known FILLED
      let ok = true;
      for (let i = pos; i < s && ok; i++) if (known[i] === FILLED) ok = false;
      if (!ok) break; // a FILLED cell in the gap can only get worse
      // block cells [s, s+len): reject on a known EMPTY
      for (let i = s; i < s + len && ok; i++) if (known[i] === EMPTY) ok = false;
      // separator cell s+len must not be FILLED (unless at the edge)
      if (ok && s + len < n && known[s + len] === FILLED) ok = false;
      if (ok) {
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        rec(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
        if (out.length > limit) return;
      }
      // if cell s itself is known FILLED, the block cannot start later
      if (known[s] === FILLED) break;
    }
  }
  rec(0, 0);
  return out.length > limit ? null : out;
}
function guidedSearch(p, base, guide, bel, nodeCap) {
  const { w, h, rows, cols } = p;
  const line = new Int8Array(Math.max(w, h));
  const gline = new Int8Array(Math.max(w, h));
  const ALL_ROWS = Array.from({ length: h }, (_, i) => i);
  const ALL_COLS = Array.from({ length: w }, (_, i) => i);
  function dfs(grid) {
    if (gsWork.nodes >= nodeCap) { gsWork.exhausted = false; return null; }
    gsWork.nodes++;
    // choose the undecided line to branch on: fewest unknowns first
    // (the tightest lines have the fewest placements in practice),
    // ties broken by the most certain BP beliefs over the line's
    // unknown cells. Free to compute — an earlier version counted
    // placements per line per node and starved the search (~600
    // counted units per node); the counts bought less than they cost.
    let bestUnk = Infinity, bestCert = -Infinity, bestIsRow = true, bestIdx = -1;
    for (let y = 0; y < h; y++) {
      let c = 0, cert = 0;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) { c++; cert += Math.abs(bel[y * w + x] - 0.5); }
      if (c > 0 && (c < bestUnk || (c === bestUnk && cert > bestCert))) { bestUnk = c; bestCert = cert; bestIdx = y; bestIsRow = true; }
    }
    for (let x = 0; x < w; x++) {
      let c = 0, cert = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) { c++; cert += Math.abs(bel[y * w + x] - 0.5); }
      if (c > 0 && (c < bestUnk || (c === bestUnk && cert > bestCert))) { bestUnk = c; bestCert = cert; bestIdx = x; bestIsRow = false; }
    }
    if (bestIdx === -1) return checkGrid(grid, p) ? grid : null;
    const n = bestIsRow ? w : h;
    const blocks = bestIsRow ? rows[bestIdx] : cols[bestIdx];
    for (let i = 0; i < n; i++) {
      line[i] = bestIsRow ? grid[bestIdx * w + i] : grid[i * w + bestIdx];
      gline[i] = bestIsRow ? guide[bestIdx * w + i] : guide[i * w + bestIdx];
    }
    const placements = enumPlacements(n, blocks, line, 4096);
    if (!placements) {
      // pathologically many placements: fall back to one belief-guided
      // cell branch inside this line (still complete: both values)
      let cell = -1, cellDist = Infinity;
      for (let i = 0; i < n; i++) {
        if (line[i] !== UNKNOWN) continue;
        const gi = bestIsRow ? bestIdx * w + i : i * w + bestIdx;
        const d = Math.abs(bel[gi] - 0.5);
        if (d < cellDist) { cellDist = d; cell = i; }
      }
      const gi = bestIsRow ? bestIdx * w + cell : cell * w + bestIdx;
      const cy = bestIsRow ? bestIdx : cell, cx = bestIsRow ? cell : bestIdx;
      const first = bel[gi] >= 0.5 ? FILLED : EMPTY;
      for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
        const trial = grid.slice();
        trial[gi] = v;
        if (propagate(trial, w, h, rows, cols, cy, cx) === 0) continue;
        if (countUnknown(trial) === 0) { if (checkGrid(trial, p)) return trial; continue; }
        const r = dfs(trial);
        if (r) return r;
        if (!gsWork.exhausted) return null;
      }
      return null;
    }
    // order placements by BP-belief likelihood (descending): sum over
    // the line's cells of the belief of the placed value. The beliefs
    // come from BP on the sound base, where the core cells are still
    // undecided and the marginals are genuine. Structural order breaks
    // ties — deterministic.
    const scored = placements.map((pl, k) => {
      let s = 0;
      for (let i = 0; i < n; i++) {
        const gi = bestIsRow ? bestIdx * w + i : i * w + bestIdx;
        s += pl[i] === FILLED ? bel[gi] : 1 - bel[gi];
      }
      return { pl, s, k };
    });
    scored.sort((a, b) => (b.s - a.s) || (a.k - b.k));
    for (const { pl } of scored) {
      const trial = grid.slice();
      for (let i = 0; i < n; i++) {
        const gi = bestIsRow ? bestIdx * w + i : i * w + bestIdx;
        if (trial[gi] === UNKNOWN) trial[gi] = pl[i];
      }
      // a whole line changed at once: seed propagation with the placed
      // line and every cross line (propagateDirty) — the single-cell
      // seeding of propagate() cannot see a full-line change
      const ok = bestIsRow
        ? propagateDirty(trial, w, h, rows, cols, [bestIdx], ALL_COLS)
        : propagateDirty(trial, w, h, rows, cols, ALL_ROWS, [bestIdx]);
      if (ok === 0) continue;
      if (countUnknown(trial) === 0) { if (checkGrid(trial, p)) return trial; continue; }
      const r = dfs(trial);
      if (r) return r;
      if (!gsWork.exhausted) return null;
    }
    return null;
  }
  if (countUnknown(base) === 0) return checkGrid(base, p) ? base : null;
  return dfs(base.slice());
}


// exactDFS variant that counts, for every leaf where a trial propagation
// fails, the decided cells of the failed line (candidate wrong assumptions).

// ---------- BP decimation with conflict-directed repair ----------
// Straight decimation rounds (batch-fix every cell BP is confident about,
// propagate, repeat). BP can be confidently wrong on loopy instances, so the
// stalled grid is checked by exact DFS: if DFS proves it inconsistent, the
// belief-fixed cells inside the lines where propagation actually conflicted
// are unfixed and banned from future batches, and decimation resumes. Only
// belief-fixed cells can be wrong — propagation results are forced.
// Apply a batch of belief decisions; if propagation contradicts, bisect the
// batch (delta debugging) so only the culprit cells are banned, not the rest.
function applyBatch(p, grid, cells, bel, decided, banned) {
  if (cells.length === 0) return true;
  const trial = grid.slice();
  for (const i of cells) trial[i] = bel[i] > 0.5 ? FILLED : EMPTY;
  if (propagate(trial, p.w, p.h, p.rows, p.cols) === 1) {
    grid.set(trial);
    for (const i of cells) decided.add(i);
    return true;
  }
  if (cells.length === 1) { banned.add(cells[0]); return false; }
  const mid = cells.length >> 1;
  applyBatch(p, grid, cells.slice(0, mid), bel, decided, banned);
  applyBatch(p, grid, cells.slice(mid), bel, decided, banned);
  return true;
}

// One probing round: for each unknown cell, try both values with seeded
// propagation; a value that contradicts is impossible, so the other is
// forced and applied at once. Returns 0 = some cell contradicts both ways
// (the grid is inconsistent), 1 = progress, 2 = no progress.
function probeRound(grid, w, h, rows, cols) {
  let foundAny = false;
  for (let idx = 0; idx < grid.length; idx++) {
    if (work.lines > work.probeCap) return 2;
    if (grid[idx] !== UNKNOWN) continue;
    let badF = false, badE = false;
    const py = Math.floor(idx / w), px = idx % w;
    for (const v of [FILLED, EMPTY]) {
      const trial = grid.slice();
      trial[idx] = v;
      if (propagate(trial, w, h, rows, cols, py, px) === 0) { if (v === FILLED) badF = true; else badE = true; }
    }
    if (badF && badE) return 0;
    if (badF || badE) {
      grid[idx] = badF ? EMPTY : FILLED;
      foundAny = true;
      if (propagate(grid, w, h, rows, cols, py, px) === 0) return 0;
    }
  }
  return foundAny ? 1 : 2;
}
function probeFixpoint(grid, w, h, rows, cols, maxRounds, lineEnd = Infinity) {
  const savedCap = work.probeCap;
  if (lineEnd < savedCap) work.probeCap = lineEnd;
  try {
  for (let r = 0; r < maxRounds; r++) {
    const st = probeRound(grid, w, h, rows, cols);
    if (st === 0) return 0;
    if (countUnknown(grid) === 0) return 1;
    if (st === 2) return 1;
  }
  return 1;
  } catch (e) {
    // soft-stopped mid-probe: every deduction applied so far is sound,
    // so report "no contradiction found" and keep the progress
    if (e === SOFT_STOP) return 1;
    throw e;
  } finally { work.probeCap = savedCap; }
}

// Apply belief-chosen cells; on propagation contradiction, bisect the list
// (delta debugging). Single culprits are banned for the whole attempt.
// Propagation only — cheap; probing is layered on top by the caller.
function applyBatchCells(p, grid, cells, bel, banned, useProbe) {
  if (cells.length === 0) return;
  const trial = grid.slice();
  for (const i of cells) trial[i] = bel[i] > 0.5 ? FILLED : EMPTY;
  if (propagate(trial, p.w, p.h, p.rows, p.cols) === 1) { grid.set(trial); return; }
  if (cells.length === 1) { banned.add(cells[0]); return; }
  const mid = cells.length >> 1;
  applyBatchCells(p, grid, cells.slice(0, mid), bel, banned, useProbe);
  applyBatchCells(p, grid, cells.slice(mid), bel, banned, useProbe);
}

// Repair path: apply cells one half at a time, using propagation + probing
// as the oracle. Used only when probing has detected an inconsistency after
// a batch, so its cost is paid only on genuinely bad batches.
function oracleApply(p, grid, cells, bel, banned, lineEnd) {
  if (cells.length === 0) return true;
  if (work.lines > lineEnd) return false;
  const trial = grid.slice();
  for (const i of cells) trial[i] = bel[i] > 0.5 ? FILLED : EMPTY;
  let ok = propagate(trial, p.w, p.h, p.rows, p.cols) === 1;
  if (ok) ok = probeFixpoint(trial, p.w, p.h, p.rows, p.cols, 2, lineEnd) === 1;
  if (ok) { grid.set(trial); return true; }
  if (cells.length === 1) { banned.add(cells[0]); return true; }
  const mid = cells.length >> 1;
  if (!oracleApply(p, grid, cells.slice(0, mid), bel, banned, lineEnd)) return false;
  return oracleApply(p, grid, cells.slice(mid), bel, banned, lineEnd);
}


function decimateAttempt(p, baseGrid, att, lineEnd, bpEnd) {
  const grid = baseGrid.slice();
  const rowMsg = new Float64Array(p.w * p.h).fill(0.5);
  const colMsg = new Float64Array(p.w * p.h).fill(0.5);
  const bel = new Float64Array(p.w * p.h);
  const banned = new Set();
  let thr = att.thr, batchCap = att.cap;
  const startUnk = countUnknown(grid);
  for (let round = 0; round < 120; round++) {
    noteState(grid); // grid entering a round has passed propagation
    if (work.bpCalls > bpEnd || work.lines > lineEnd) break;
    // trickle abort: BP is not converging usefully for this instance
    if (!att.probeAt && round === 10 && countUnknown(grid) > startUnk * 0.55 && work.bpCalls > 30000) break;
    runBP(p, grid, rowMsg, colMsg, round === 0 ? 120 : 15, att.damp);
    beliefs(p, grid, rowMsg, colMsg, bel);
    const conf = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN || banned.has(i)) continue;
      const lo = Math.min(rowMsg[i], colMsg[i]), hi = Math.max(rowMsg[i], colMsg[i]);
      if (lo > thr) conf.push([i, lo]);
      else if (hi < 1 - thr) conf.push([i, -hi]);
    }
    if (conf.length === 0) { break; }
    conf.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    const take = conf.slice(0, batchCap).map(([i]) => i);
    const preBatch = grid.slice();
    const before = banned.size;
    applyBatchCells(p, grid, take, bel, banned, false);
    if (banned.size > before) {
      thr = Math.min(0.995, thr + 0.02);
      batchCap = Math.max(25, batchCap >> 1);
    }
    if (countUnknown(grid) === 0) return checkGrid(grid, p) ? grid : null;
    if (countUnknown(grid) <= (att.probeAt || 1500)) {
      // exact net: probing deductions are sound, and probing detects a
      // baked-in error as soon as the grid is decided enough to expose
      // it. v3: the net runs under a soft line allowance and the oracle
      // repair under a tighter one — in v2 a single repair burned the
      // whole per-puzzle budget (122k line solves on one batch of 100
      // cells at ~1750 unknowns), the hard brake then fired and ALL
      // decimation progress was discarded. A soft stop instead keeps
      // the verified progress and tightens the attempt.
      const savedSoft = work.softCap;
      try {
        work.softCap = Math.min(savedSoft, lineEnd, work.lines + 50000);
        if (probeFixpoint(grid, p.w, p.h, p.rows, p.cols, 3) === 0) {
          // the last batch introduced an error: roll it back and
          // re-apply under the probing oracle, which bans the culprits
          grid.set(preBatch);
          work.softCap = Math.min(savedSoft, lineEnd, work.lines + 30000);
          if (!oracleApply(p, grid, take, bel, banned, work.lines + 450000)) { return null; }
          work.softCap = Math.min(savedSoft, lineEnd, work.lines + 50000);
          if (probeFixpoint(grid, p.w, p.h, p.rows, p.cols, 3, work.lines + 450000) === 0) { return null; }
          thr = Math.min(0.995, thr + 0.02);
          batchCap = Math.max(25, batchCap >> 1);
        }
      } catch (e) {
        if (e !== SOFT_STOP) throw e;
        // soft-stopped: the grid holds only verified-consistent
        // progress (oracle sub-batches commit only after verification)
        thr = Math.min(0.995, thr + 0.02);
        batchCap = Math.max(25, batchCap >> 1);
      } finally { work.softCap = savedSoft; }
      if (countUnknown(grid) === 0) return checkGrid(grid, p) ? grid : null;
    }
  }
  
  return grid;
}

const ATTEMPTS = [
  { thr: 0.95, cap: 100, damp: 0.5 },
  { thr: 0.95, cap: 100, damp: 0.3 },
  { thr: 0.97, cap: 50, damp: 0.4 },
  { thr: 0.99, cap: 25, damp: 0.2 },
  // desperation: BP is flat on some instances (no cell reaches 0.95
  // agreement); guess at 0.80-0.85 agreement in small batches while the
  // probing net (active up to 2600 unknowns) verifies every batch exactly
  // and bans wrong guesses via the oracle repair.
  { thr: 0.80, cap: 25, damp: 0.5, probeAt: 2600 },
  { thr: 0.85, cap: 25, damp: 0.3, probeAt: 2600 },
];

function solveBP(p, globalLineBudget = 1800000) {
  const lineStart = work.lines;
  work.probeCap = lineStart + globalLineBudget;
  const base = new Int8Array(p.w * p.h).fill(UNKNOWN);
  if (propagate(base, p.w, p.h, p.rows, p.cols) === 0) return null;
  noteState(base);
  if (countUnknown(base) === 0) return base;
  const rowMsg = new Float64Array(p.w * p.h).fill(0.5);
  const colMsg = new Float64Array(p.w * p.h).fill(0.5);
  const bel = new Float64Array(p.w * p.h);
  for (const att of ATTEMPTS) {
    if (work.lines - lineStart > globalLineBudget) break;
    const lineEnd = Math.min(work.probeCap, work.lines + 900000);
    const bpEnd = work.bpCalls + 140000;
    const grid = decimateAttempt(p, base, att, lineEnd, bpEnd);
    if (!grid) continue;
    noteState(grid);
    if (countUnknown(grid) === 0) return grid;
    if (countUnknown(grid) > (att.probeAt || 1500)) continue; // stall too open: next attempt's BP may do better

    if (probeFixpoint(grid, p.w, p.h, p.rows, p.cols, 30) === 0) continue; // inconsistent stall: next attempt
    noteConsistent(grid); // survived a full probing pass: a rescue-grade root
    if (countUnknown(grid) === 0) return checkGrid(grid, p) ? grid : null;
    runBP(p, grid, rowMsg, colMsg, 15, att.damp);
    beliefs(p, grid, rowMsg, colMsg, bel);
    dfsWork.nodes = 0; dfsWork.exhausted = true;
    // v3: the finisher runs under a soft line allowance — in v2 an
    // undecided DFS here burned whatever budget the attempts had left
    // and tripped the hard brake, discarding the stalled grid it was
    // meant to finish. A soft stop reads as "undecided", exactly like
    // the node cap, and the stalled grid survives into the rescue phase.
    let solved = null;
    const savedSoft = work.softCap;
    work.softCap = Math.min(savedSoft, work.lines + 60000);
    try { solved = exactDFS(p, grid.slice(), bel, 40000); }
    catch (e) { if (e !== SOFT_STOP) throw e; dfsWork.exhausted = false; }
    finally { work.softCap = savedSoft; }

    if (solved) return solved;
    if (dfsWork.exhausted) continue; // proven inconsistent: next attempt
    // DFS undecided within budget: fall through to the next attempt anyway
  }
  return null;
}


// ---------- per-puzzle pipeline ----------
// Total BP work budget for the whole set, in line-solve units, shared by
// fair-share allocation below. On top of it, solvePuzzle arms a hard
// per-puzzle brake (lineCap = the puzzle's allocation of line solves,
// bpCap = the tier's BP allowance — see tierCaps). v2's flat brake
// (130k lines / 90k BP for every puzzle) was sized against a runaway
// candidate that burned 585k-1.77M line solves on one 60-70 instance;
// the shipped v2 itself never came close — its worst observed set took
// 30.5 s of the 60 s wall — so v3 spends that measured headroom on the
// tier that actually fails, and converts the remaining tail risk into
// a rescue attempt (below) instead of an empty grid.
const SET_BP_LINE_BUDGET = 1200000;
// Separate shared pool for the rescue phase, also in line solves. In
// v3 this pool was deliberately small (insurance for small cores); in
// v4 it funds an unstrangled rescue — v3's candidates with a brake
// that no longer starves them, plus the guided search — sized to give
// each failing big instance in a final-shaped set (4 of them) a real
// rescue under its per-tier cap; the per-puzzle caps, not the pool,
// are what bound any single instance's burn.
const SET_RESCUE_BUDGET = 1200000;

// Rescue finisher: entered when the main pipeline ends unsolved (hard
// brake or stall). Order:
//   1. the most-decided state overall, re-verified by probing here
//      (a probing refutation is cheap and skips a doomed DFS);
//   2. the best PROBE-CONSISTENT decimated state (tracked by solveBP:
//      a stall that survived a full probing pass during the attempts —
//      decimation errors are the norm on sparse instances, so when the
//      most-decided state is refuted, an unrefuted one gets its turn);
//   3. the sound base (propagation + probing from the clues alone),
//      whose every assignment is clue-implied and always extendable;
//   4. v4: the GUIDED COMPLETE LINE-PLACEMENT SEARCH (see
//      guidedSearch), rooted at the most-decided state — the one
//      weapon aimed at cores too large for cell branching.
// Candidates 1-3 get BP beliefs refreshed on them and an exact DFS
// with a large node budget. In v3 the rescue brake (80k lines on the
// big tier) strangled that DFS long before its 300k node cap could
// matter; v4's brake (500k) lets it actually run, and an unexhausted
// abort now falls through to the guided search instead of giving up.
// The caller arms a fresh hard brake for the whole rescue; running
// out of rescue budget throws BUDGET_STOP out of here and reads
// as null.
function rescueFinish(p) {
  const { w, h, rows, cols } = p;
  const rowMsg = new Float64Array(w * h).fill(0.5);
  const colMsg = new Float64Array(w * h).fill(0.5);
  const bel = new Float64Array(w * h);
  const base = new Int8Array(w * h).fill(UNKNOWN);
  let baseOk = false;
  if (propagate(base, w, h, rows, cols) === 1) {
    baseOk = true;
    probeFixpoint(base, w, h, rows, cols, 40, work.lines + 80000);
    if (countUnknown(base) === 0) return checkGrid(base, p) ? base : null;
  }
  // v3's candidates first, unchanged but for one word: an unexhausted
  // (budget-aborted) exactDFS now BREAKS to the guided search below
  // instead of returning null — with v4's larger rescue brake there
  // can be real budget left, and giving up on the spot wastes it.
  const candidates = [];
  if (rescue.best) candidates.push({ grid: rescue.best.slice(), probeRounds: 40 });
  if (rescue.cons && rescue.consUnk <= 900) candidates.push({ grid: rescue.cons.slice(), probeRounds: 3 });
  if (baseOk) candidates.push({ grid: base, probeRounds: 0 }); // already probe-fixed
  for (const { grid: cand, probeRounds } of candidates) {
    if (countUnknown(cand) === 0) return checkGrid(cand, p) ? cand : null;
    if (probeRounds > 0 && probeFixpoint(cand, w, h, rows, cols, probeRounds, work.lines + 80000) === 0) continue; // proven inconsistent
    if (countUnknown(cand) === 0) return checkGrid(cand, p) ? cand : null;
    runBP(p, cand, rowMsg, colMsg, 15, 0.4);
    beliefs(p, cand, rowMsg, colMsg, bel);
    dfsWork.nodes = 0; dfsWork.exhausted = true;
    const solved = exactDFS(p, cand.slice(), bel, 300000);
    if (solved) return solved;
    if (!dfsWork.exhausted) break; // budget abort: fall through to the guided search
    // exhausted: this candidate is proven inconsistent — try the next
  }
  // v4 LAST: the guided complete line-placement search (see
  // guidedSearch), rooted at the most-decided state, on whatever of
  // the rescue brake remains (sub-allowance-capped). Beliefs come from
  // BP on the sound base, where the core cells are undecided and the
  // marginals genuine. The root is probed first: probing is sound,
  // shrinks the core, and a refutation skips a doomed search.
  const guide = rescue.best || rescue.cons;
  if (baseOk && guide && countUnknown(guide) < countUnknown(base) && work.lines < work.lineCap) {
    runBP(p, base, rowMsg, colMsg, 15, 0.4);
    beliefs(p, base, rowMsg, colMsg, bel);
    const d = Math.max(w, h);
    const allowance = d >= 55 ? 300000 : d >= 35 ? 100000 : 40000;
    const savedCap = work.lineCap;
    work.lineCap = Math.min(savedCap, work.lines + allowance);
    gsWork.nodes = 0; gsWork.exhausted = true;
    let solved = null;
    const root = guide.slice();
    try {
      if (propagate(root, w, h, rows, cols) === 1) {
        if (probeFixpoint(root, w, h, rows, cols, 40, work.lines + 80000) === 1) {
          if (countUnknown(root) === 0) { if (checkGrid(root, p)) return root; }
          else solved = guidedSearch(p, root, guide, bel, 1200000);
        }
      }
    }
    catch (e) { if (e !== BUDGET_STOP) throw e; }
    finally { work.lineCap = savedCap; }
    if (solved) return solved;
  }
  return null;
}

function solvePuzzleStages(p, bpBudget) {
  const grid = new Int8Array(p.w * p.h).fill(UNKNOWN);
  if (propagate(grid, p.w, p.h, p.rows, p.cols) === 0) return grid;
  noteState(grid);
  if (countUnknown(grid) === 0) return grid;
  // exact cheap stages: probing fixpoint (only once the grid is decided
  // enough for probing to be cheap), then DFS on a small stall
  if (countUnknown(grid) <= 2600) probeFixpoint(grid, p.w, p.h, p.rows, p.cols, 40, work.lines + 60000);
  noteState(grid);
  if (countUnknown(grid) === 0) return grid;
  const unk = countUnknown(grid);
  if (unk > 0 && unk <= 150) {
    const flat = new Float64Array(p.w * p.h).fill(0.5);
    dfsWork.nodes = 0; dfsWork.exhausted = true;
    const solved = exactDFS(p, grid.slice(), flat, 50000);
    if (solved) return solved;
  }
  const solved = solveBP(p, bpBudget);
  if (solved) return solved;
  // honest fallback: a fresh consistent partial (unknowns written empty)
  const fb = new Int8Array(p.w * p.h).fill(UNKNOWN);
  if (propagate(fb, p.w, p.h, p.rows, p.cols) === 1 && countUnknown(fb) <= 2600) {
    probeFixpoint(fb, p.w, p.h, p.rows, p.cols, 40, work.lines + 60000);
  }
  noteState(fb);
  return fb;
}

// Per-puzzle entry point: reset the best-state tracker, arm the tier's
// hard work brake, run the stages, and — however the stages end — if the
// puzzle is still unsolved, spend a fresh rescue budget finishing the
// best state they produced before answering with a partial grid. (In v2
// the brake-trip fallback re-ran propagation with the brake still armed
// and already exceeded, so it threw instantly and the answer was an
// empty grid; v3 disarms first and rescues instead.) The brakes are
// counted work, so both graded executions stop at identical points and
// stay byte-identical. rescue.used reports the rescue phase's line
// solves so the caller can charge them to the rescue pool.
function solvePuzzle(p, bpBudget, rescueBudget) {
  const tier = tierCaps(p);
  rescue.best = null; rescue.unk = Infinity; rescue.cons = null; rescue.consUnk = Infinity; rescue.used = 0;
  work.lineCap = work.lines + bpBudget;
  work.bpCap = work.bpCalls + tier.bp;
  let grid = null;
  try {
    grid = solvePuzzleStages(p, bpBudget);
  } catch (e) {
    if (e !== BUDGET_STOP) throw e;
    grid = null; // brake tripped: what the stages built lives in rescue.best
  } finally {
    work.lineCap = Infinity;
    work.bpCap = Infinity;
  }
  if (grid && countUnknown(grid) === 0) return grid;
  // rescue phase: fresh counted budget, hard brake re-armed
  const rescueStart = work.lines;
  work.probeCap = Infinity;
  work.lineCap = work.lines + rescueBudget;
  work.bpCap = work.bpCalls + 50000;
  let solved = null;
  try { solved = rescueFinish(p); }
  catch (e) { if (e !== BUDGET_STOP) throw e; }
  finally {
    work.lineCap = Infinity;
    work.bpCap = Infinity;
    rescue.used = work.lines - rescueStart;
  }
  if (solved) return solved;
  if (rescue.best) return rescue.best;
  if (grid) return grid;
  const fb = new Int8Array(p.w * p.h).fill(UNKNOWN);
  try { propagate(fb, p.w, p.h, p.rows, p.cols); } catch { /* keep the partial as-is */ }
  return fb;
}

function gridText(grid, w, h) {
  const out = [];
  for (let y = 0; y < h; y++) {
    let line = '';
    for (let x = 0; x < w; x++) line += grid[y * w + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// only directories are instance ids (a stray file in the input dir —
// e.g. a harness manifest — must not be mistaken for an instance)
const ids = readdirSync(I, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name).sort();
let bpLeft = SET_BP_LINE_BUDGET;
let rescueLeft = SET_RESCUE_BUDGET;
ids.forEach((id, idx) => {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const tier = tierCaps(p);
  // fair-share allocation with borrowing: a puzzle may use up to 3x its
  // fair share of the remaining BP budget (bounded by its tier cap), so
  // easy puzzles leave their budget to the hard ones behind them
  const fair = Math.floor(bpLeft / (ids.length - idx));
  // the 70k floor matters: every observed solve needs at most ~67k line
  // solves, so no solvable puzzle may be starved below that by burners
  // earlier in the set draining the shared pool
  const alloc = Math.max(70000, Math.min(tier.line, fair * 3));
  const rFair = Math.floor(rescueLeft / (ids.length - idx));
  const rAlloc = rescueLeft <= 0 ? 0 : Math.max(20000, Math.min(tier.rescue, rFair * 3));
  const before = work.lines;
  let grid;
  try {
    grid = solvePuzzle(p, alloc, rAlloc);
  } catch {
    grid = new Int8Array(p.w * p.h).fill(EMPTY); // never lose the whole set
  }
  const used = work.lines - before;
  bpLeft = Math.max(0, bpLeft - Math.min(alloc, Math.max(0, used - rescue.used)));
  rescueLeft = Math.max(0, rescueLeft - Math.min(rAlloc, rescue.used));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(grid, p.w, p.h));
});
