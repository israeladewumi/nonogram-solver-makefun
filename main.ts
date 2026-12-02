// Nonogram solver for make.fun nonogram-solver-01.
// Method: exact line solving by DP over block placements (forward/backward passes, cached per line
// pattern), queue propagation with a trail (undo stack), probing with capped trials (each unknown
// cell tried both ways; contradictions rule values out, agreements are kept), then depth-first search
// with restarts: branch on whole-line placements when a line has few left, otherwise on the cell whose
// placement marginal is closest to even in the most constrained line. All budgets count work units
// (line solves), never the clock, so two executions write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;

interface Puzzle { w: number; h: number; rows: number[][]; cols: number[][]; }

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const parse = (s: string): number[] => {
    const v = s.trim().split(/\s+/).map(Number);
    return v.length === 1 && v[0] === 0 ? [] : v;
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(parse(lines[1 + y]!));
  for (let x = 0; x < w; x++) cols.push(parse(lines[1 + h + x]!));
  return { w, h, rows, cols };
}

const MAXL = 128;
const MAXK = 64;
const ePre = new Int16Array(MAXL + 1);
const fPre = new Int16Array(MAXL + 1);
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const fillMark = new Int16Array(MAXL + 1);
const cntF = new Float64Array((MAXK + 1) * (MAXL + 1));
const cntB = new Float64Array((MAXK + 1) * (MAXL + 2));

// Exact line solve: writes forced values into out[0..L); false on contradiction.
function solveLine(cells: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    const c = cells[i]!;
    ePre[i + 1] = ePre[i]! + (c === EMP ? 1 : 0);
    fPre[i + 1] = fPre[i]! + (c === FIL ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = fPre[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const pbase = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FIL;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && ePre[i]! - ePre[s]! === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && cells[s - 1] !== FIL && fwd[pbase + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fPre[L]! - fPre[i]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const nbase = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FIL && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && ePre[e]! - ePre[i]! === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && cells[e] !== FIL && bwd[nbase + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (ePre[s + len]! - ePre[s]! !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FIL && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s] = fillMark[s]! + 1;
      fillMark[e] = fillMark[e]! - 1;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const canF = run > 0;
    let canE = false;
    if (cells[c] !== FIL) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE = true; break; }
      }
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? UNK : canF ? FIL : EMP;
  }
  return true;
}

// Placement counting DP (forward+backward). Fills cntF/cntB/ePre/fPre. Returns total placements.
function countDP(cells: Int8Array, L: number, clue: number[]): number {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    const c = cells[i]!;
    ePre[i + 1] = ePre[i]! + (c === EMP ? 1 : 0);
    fPre[i + 1] = fPre[i]! + (c === FIL ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cntF[i] = fPre[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const pbase = (j - 1) * W1;
    cntF[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = cells[i - 1] !== FIL ? cntF[base + i - 1]! : 0;
      const s = i - len;
      if (s >= 0 && ePre[i]! - ePre[s]! === 0) {
        if (j === 1) v += cntF[s]!;
        else if (s >= 1 && cells[s - 1] !== FIL) v += cntF[pbase + s - 1]!;
      }
      cntF[base + i] = v;
    }
  }
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) cntB[k * W2 + i] = fPre[L]! - fPre[i]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const nbase = (j + 1) * W2;
    cntB[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = cells[i] !== FIL ? cntB[base + i + 1]! : 0;
      const e = i + len;
      if (e <= L && ePre[e]! - ePre[i]! === 0) {
        if (j === k - 1) v += cntB[k * W2 + e]!;
        else if (e < L && cells[e] !== FIL) v += cntB[nbase + e + 1]!;
      }
      cntB[base + i] = v;
    }
  }
  return cntF[k * W1 + L]!;
}

// Per-cell filled-placement counts (marginals x total). Assumes countDP just ran.
function cellMarginals(cells: Int8Array, L: number, clue: number[], out: Float64Array): void {
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i < L; i++) out[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (ePre[s + len]! - ePre[s]! !== 0) continue;
      const left = j === 0 ? cntF[s]! : s >= 1 && cells[s - 1] !== FIL ? cntF[j * W1 + s - 1]! : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? cntB[k * W2 + e]! : e < L && cells[e] !== FIL ? cntB[(j + 1) * W2 + e + 1]! : 0;
      if (right === 0) continue;
      const ways = left * right;
      for (let i = s; i < e; i++) out[i] = out[i]! + ways;
    }
  }
}

function enumeratePlacements(cells: Int8Array, L: number, clue: number[], cap: number): Int8Array[] {
  const k = clue.length;
  const tmp = new Int8Array(L);
  if (!solveLine(cells, L, clue, tmp)) return [];
  const W1 = L + 1;
  const W2 = L + 2;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMP);
  const rec = (j: number, start: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      if (fPre[L]! - fPre[start]! === 0) out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    for (let s = start; s + len <= L; s++) {
      if (ePre[s + len]! - ePre[s]! !== 0) continue;
      if (fPre[s]! - fPre[start]! !== 0) break;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FIL && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let i = s; i < e; i++) cur[i] = FIL;
      rec(j + 1, j === k - 1 ? e : e + 1);
      for (let i = s; i < e; i++) cur[i] = EMP;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Seeded RNG (mulberry32) for restart randomization; seeded from puzzle content, deterministic.
function makeRng(seedInit: number): () => number {
  let seed = seedInit >>> 0;
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface CacheEntry { pat: Int8Array; out: Int8Array; ok: boolean; }

class Solver {
  p: Puzzle;
  grid: Int8Array;
  trail: Int32Array;
  trailLen = 0;
  queue: Int32Array;
  qHead = 0;
  qTail = 0;
  inQueue: Uint8Array;
  work = 0;
  unkCount: number;
  lineUnk: Int32Array;
  lineCells: Int32Array[] = [];
  lineClues: number[][] = [];
  lineLens: number[] = [];
  cellRow: Int32Array;
  cellCol: Int32Array;
  scratchIn = new Int8Array(MAXL);
  scratchOut = new Int8Array(MAXL);
  marg = new Float64Array(MAXL);
  nLines: number;
  cache = new Map<number, CacheEntry>();
  stamp: Int32Array;
  stampVal: Int8Array;
  stampCur = 0;
  rng: () => number;
  nodes = 0;

  constructor(p: Puzzle) {
    this.p = p;
    const { w, h } = p;
    const N = w * h;
    this.grid = new Int8Array(N);
    this.trail = new Int32Array(N * 2 + 16);
    this.nLines = h + w;
    this.queue = new Int32Array(this.nLines * 2 + 16);
    this.inQueue = new Uint8Array(this.nLines);
    this.unkCount = N;
    this.lineUnk = new Int32Array(this.nLines);
    this.cellRow = new Int32Array(N);
    this.cellCol = new Int32Array(N);
    this.stamp = new Int32Array(N);
    this.stampVal = new Int8Array(N);
    let seed = 2166136261;
    const mix = (v: number) => { seed = Math.imul(seed ^ v, 16777619); };
    mix(w); mix(h);
    for (const r of p.rows) for (const v of r) mix(v + 1);
    for (const c of p.cols) for (const v of c) mix(v + 7);
    this.rng = makeRng(seed);
    for (let y = 0; y < h; y++) {
      const idx = new Int32Array(w);
      for (let x = 0; x < w; x++) {
        idx[x] = y * w + x;
        this.cellRow[y * w + x] = y;
        this.cellCol[y * w + x] = h + x;
      }
      this.lineCells.push(idx);
      this.lineClues.push(p.rows[y]!);
      this.lineLens.push(w);
      this.lineUnk[y] = w;
    }
    for (let x = 0; x < w; x++) {
      const idx = new Int32Array(h);
      for (let y = 0; y < h; y++) idx[y] = y * w + x;
      this.lineCells.push(idx);
      this.lineClues.push(p.cols[x]!);
      this.lineLens.push(h);
      this.lineUnk[h + x] = h;
    }
  }

  enqueue(line: number): void {
    if (!this.inQueue[line]) {
      this.inQueue[line] = 1;
      this.queue[this.qTail++] = line;
    }
  }
  enqueueAll(): void { for (let i = 0; i < this.nLines; i++) this.enqueue(i); }
  setCell(cell: number, v: number): boolean {
    const cur = this.grid[cell]!;
    if (cur === v) return true;
    if (cur !== UNK) return false;
    this.grid[cell] = v;
    this.trail[this.trailLen++] = cell;
    this.unkCount--;
    this.lineUnk[this.cellRow[cell]!]!--;
    this.lineUnk[this.cellCol[cell]!]!--;
    this.enqueue(this.cellRow[cell]!);
    this.enqueue(this.cellCol[cell]!);
    return true;
  }
  checkpoint(): number { return this.trailLen; }
  undo(cp: number): void {
    while (this.trailLen > cp) {
      const cell = this.trail[--this.trailLen]!;
      this.grid[cell] = UNK;
      this.unkCount++;
      this.lineUnk[this.cellRow[cell]!]!++;
      this.lineUnk[this.cellCol[cell]!]!++;
    }
    this.qHead = 0;
    this.qTail = 0;
    this.inQueue.fill(0);
  }
  // Cached line solve for `line` using scratchIn (already filled). Returns ok; output in scratchOut.
  solveLineCached(line: number): boolean {
    const L = this.lineLens[line]!;
    const cells = this.scratchIn;
    let hash = (line + 1) * 2654435761;
    for (let i = 0; i < L; i++) hash = Math.imul(hash ^ (cells[i]! + 1), 16777619);
    const hit = this.cache.get(hash);
    if (hit && hit.pat.length === L) {
      let same = true;
      for (let i = 0; i < L; i++) if (hit.pat[i] !== cells[i]) { same = false; break; }
      if (same) {
        this.work += 0.08;
        if (hit.ok) for (let i = 0; i < L; i++) this.scratchOut[i] = hit.out[i]!;
        return hit.ok;
      }
    }
    this.work += 1;
    const ok = solveLine(cells, L, this.lineClues[line]!, this.scratchOut);
    if (this.cache.size > 400000) this.cache.clear();
    this.cache.set(hash, { pat: cells.slice(0, L), out: this.scratchOut.slice(0, L), ok });
    return ok;
  }
  // Propagate queued lines. workCap: stop early with 'capped' once work exceeds it (trial use).
  propagate(workCap: number = Infinity): string {
    while (this.qHead < this.qTail) {
      const line = this.queue[this.qHead++]!;
      this.inQueue[line] = 0;
      if (this.lineUnk[line] === 0) {
        const idx = this.lineCells[line]!;
        const L = this.lineLens[line]!;
        for (let i = 0; i < L; i++) this.scratchIn[i] = this.grid[idx[i]!]!;
        if (!this.lineFits(this.scratchIn, L, this.lineClues[line]!)) return 'contradiction';
        continue;
      }
      const idx = this.lineCells[line]!;
      const L = this.lineLens[line]!;
      for (let i = 0; i < L; i++) this.scratchIn[i] = this.grid[idx[i]!]!;
      if (!this.solveLineCached(line)) return 'contradiction';
      for (let i = 0; i < L; i++) {
        const want = this.scratchOut[i]!;
        if (want !== UNK && this.scratchIn[i] === UNK) {
          if (!this.setCell(idx[i]!, want)) return 'contradiction';
        }
      }
      if (this.work > workCap) return 'capped';
    }
    this.qHead = 0;
    this.qTail = 0;
    return 'ok';
  }
  lineFits(cells: Int8Array, L: number, clue: number[]): boolean {
    let j = 0;
    let run = 0;
    for (let i = 0; i <= L; i++) {
      const f = i < L && cells[i] === FIL;
      if (f) run++;
      else if (run > 0) {
        if (clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    return j === clue.length;
  }
  verify(): boolean {
    const { w, h, rows, cols } = this.p;
    const line = new Int8Array(Math.max(w, h));
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) line[x] = this.grid[y * w + x]!;
      if (!this.lineFits(line, w, rows[y]!)) return false;
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) line[y] = this.grid[y * w + x]!;
      if (!this.lineFits(line, h, cols[x]!)) return false;
    }
    return true;
  }
  lineCellsInto(line: number): Int8Array {
    const idx = this.lineCells[line]!;
    const L = this.lineLens[line]!;
    for (let i = 0; i < L; i++) this.scratchIn[i] = this.grid[idx[i]!]!;
    return this.scratchIn;
  }
}

// Trial with capped propagation. Returns status; caller undos to cp.
function trial(s: Solver, cell: number, value: number, cap: number): string {
  if (!s.setCell(cell, value)) return 'contradiction';
  const r = s.propagate(s.work + cap);
  if (r === 'contradiction') return 'contradiction';
  if (r === 'capped') return 'capped';
  return s.unkCount === 0 ? 'solved' : 'stuck';
}

// Probing. budget: work cap. trialCap: per-trial work cap. maxLineUnk: only probe cells in lines with
// at most this many unknowns (Infinity = all). Returns 'solved'|'contradiction'|'stuck'.
function probe(s: Solver, budget: number, trialCap: number, maxLineUnk: number): string {
  let r = s.propagate();
  if (r === 'contradiction') return 'contradiction';
  if (s.unkCount === 0) return s.verify() ? 'solved' : 'contradiction';
  for (let round = 0; round < 1000; round++) {
    if (s.work > budget) return 'stuck';
    // candidate cells: unknowns in lines with lineUnk <= maxLineUnk, ordered by min line unk
    const cells: number[] = [];
    for (let i = 0; i < s.grid.length; i++) {
      if (s.grid[i] !== UNK) continue;
      if (Math.min(s.lineUnk[s.cellRow[i]!]!, s.lineUnk[s.cellCol[i]!]!) <= maxLineUnk) cells.push(i);
    }
    if (cells.length === 0) return 'stuck';
    cells.sort((a, b) => {
      const ka = Math.min(s.lineUnk[s.cellRow[a]!]!, s.lineUnk[s.cellCol[a]!]!);
      const kb = Math.min(s.lineUnk[s.cellRow[b]!]!, s.lineUnk[s.cellCol[b]!]!);
      return ka - kb || a - b;
    });
    let moved = false;
    for (const cell of cells) {
      if (s.grid[cell] !== UNK) continue;
      if (s.work > budget) return 'stuck';
      const cp = s.checkpoint();
      const aStart = s.trailLen;
      const a = trial(s, cell, FIL, trialCap);
      if (a === 'solved') return 'solved';
      s.stampCur++;
      const stamp = s.stampCur;
      if (a !== 'contradiction') {
        for (let t = aStart; t < s.trailLen; t++) {
          const c = s.trail[t]!;
          s.stamp[c] = stamp;
          s.stampVal[c] = s.grid[c]!;
        }
      }
      s.undo(cp);
      const bStart = s.trailLen;
      const b = trial(s, cell, EMP, trialCap);
      if (b === 'solved') return 'solved';
      if (a === 'contradiction' && b === 'contradiction') return 'contradiction';
      // collect conclusions while B state is live
      const toSetCells: number[] = [];
      const toSetVals: number[] = [];
      if (a === 'contradiction') { toSetCells.push(cell); toSetVals.push(EMP); }
      else if (b === 'contradiction') { toSetCells.push(cell); toSetVals.push(FIL); }
      else {
        for (let t = bStart; t < s.trailLen; t++) {
          const c = s.trail[t]!;
          if (c !== cell && s.stamp[c] === stamp && s.stampVal[c] === s.grid[c]) {
            toSetCells.push(c);
            toSetVals.push(s.grid[c]!);
          }
        }
      }
      s.undo(cp);
      if (toSetCells.length > 0) {
        for (let i = 0; i < toSetCells.length; i++) {
          if (!s.setCell(toSetCells[i]!, toSetVals[i]!)) return 'contradiction';
        }
        r = s.propagate();
        if (r === 'contradiction') return 'contradiction';
        if (s.unkCount === 0) return s.verify() ? 'solved' : 'contradiction';
        moved = true;
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

interface Frame {
  cp: number;
  kind: 'cell' | 'line';
  cell: number;
  values: number[];
  placements: Int8Array[] | null;
  line: number;
  next: number;
}

function applyPlacement(s: Solver, line: number, placement: Int8Array): boolean {
  const idx = s.lineCells[line]!;
  for (let i = 0; i < idx.length; i++) if (!s.setCell(idx[i]!, placement[i]!)) return false;
  return true;
}

function chooseBranch(s: Solver, randomize: boolean): Frame | null {
  const lines: number[] = [];
  for (let l = 0; l < s.nLines; l++) if (s.lineUnk[l]! > 0) lines.push(l);
  lines.sort((a, b) => s.lineUnk[a]! - s.lineUnk[b]! || a - b);
  // evaluate placement counts for the most constrained lines
  let bestLine = -1;
  let bestCount = Infinity;
  const candLines = lines.slice(0, 14);
  for (const line of candLines) {
    const cells = s.lineCellsInto(line);
    const L = s.lineLens[line]!;
    s.work += 1;
    const n = countDP(cells, L, s.lineClues[line]!);
    if (n === 0) return { cp: 0, kind: 'cell', cell: -2, values: [], placements: null, line: -1, next: 0 }; // contradiction marker
    if (n < bestCount) { bestCount = n; bestLine = line; }
    if (n <= 48) {
      const placements = enumeratePlacements(cells, L, s.lineClues[line]!, 48);
      if (placements.length >= 1) {
        const order = placements.map((_, i) => i);
        if (randomize) {
          for (let i = order.length - 1; i > 0; i--) {
            const j = Math.floor(s.rng() * (i + 1));
            const t = order[i]!; order[i] = order[j]!; order[j] = t;
          }
        }
        return { cp: 0, kind: 'line', cell: -1, values: order, placements, line, next: 0 };
      }
    }
  }
  // cell branching on max-entropy cell of the best (fewest placements) line, considering a few lines
  let bestCell = -1;
  let bestScore = -1;
  let bestOrder: number[] = [FIL, EMP];
  const evalLines = bestLine >= 0 ? [bestLine, ...candLines.filter((l) => l !== bestLine).slice(0, 3)] : candLines.slice(0, 4);
  for (const line of evalLines) {
    const cells = s.lineCellsInto(line);
    const L = s.lineLens[line]!;
    s.work += 1;
    const total = countDP(cells, L, s.lineClues[line]!);
    if (total === 0) continue;
    cellMarginals(cells, L, s.lineClues[line]!, s.marg);
    const idx = s.lineCells[line]!;
    for (let i = 0; i < L; i++) {
      if (cells[i] !== UNK) continue;
      const frac = s.marg[i]! / total;
      let score = Math.min(frac, 1 - frac);
      if (randomize) score += s.rng() * 0.02;
      if (score > bestScore) {
        bestScore = score;
        bestCell = idx[i]!;
        bestOrder = frac >= 0.5 ? [FIL, EMP] : [EMP, FIL];
        if (randomize && s.rng() < 0.25) bestOrder = [bestOrder[1]!, bestOrder[0]!];
      }
    }
  }
  if (bestCell < 0) {
    const line = lines[0]!;
    const idx = s.lineCells[line]!;
    for (let i = 0; i < idx.length; i++) if (s.grid[idx[i]!] === UNK) { bestCell = idx[i]!; break; }
  }
  return { cp: 0, kind: 'cell', cell: bestCell, values: bestOrder, placements: null, line: -1, next: 0 };
}

// DFS with node budget; returns 'solved' | 'contradiction' (tree exhausted) | 'stuck' (budget out).
function dfs(s: Solver, workBudget: number, nodeBudget: number, probeDepth: number, randomize: boolean): string {
  const stack: Frame[] = [];
  let nodes = 0;
  const enterNode = (depth: number): string => {
    if (s.unkCount === 0) return s.verify() ? 'solved' : 'contradiction';
    if (depth <= probeDepth || s.unkCount <= 900) {
      const r = probe(s, workBudget, 400, Infinity);
      if (r !== 'stuck') return r;
    }
    return 'stuck';
  };
  let r = s.propagate();
  if (r === 'contradiction') return 'contradiction';
  r = enterNode(0);
  if (r !== 'stuck') return r;
  const rootFrame = chooseBranch(s, randomize);
  if (!rootFrame || rootFrame.cell === -2) return 'contradiction';
  rootFrame.cp = s.checkpoint();
  stack.push(rootFrame);
  while (stack.length > 0) {
    if (s.work > workBudget || nodes > nodeBudget) return 'stuck';
    const fr = stack[stack.length - 1]!;
    if (fr.next >= fr.values.length) { s.undo(fr.cp); stack.pop(); continue; }
    s.undo(fr.cp);
    const v = fr.values[fr.next++]!;
    nodes++;
    s.nodes++;
    let ok = true;
    if (fr.kind === 'cell') ok = s.setCell(fr.cell, v);
    else ok = applyPlacement(s, fr.line, fr.placements![v]!);
    if (!ok) continue;
    if (s.propagate() === 'contradiction') continue;
    r = enterNode(stack.length);
    if (r === 'solved') return 'solved';
    if (r === 'contradiction') continue;
    const child = chooseBranch(s, randomize);
    if (!child || child.cell === -2) continue;
    child.cp = s.checkpoint();
    stack.push(child);
  }
  return 'contradiction';
}

const LUBY = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 16];

function solvePuzzle(p: Puzzle, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const s = new Solver(p);
  s.enqueueAll();
  let r = s.propagate();
  if (r === 'contradiction') return { grid: s.grid, solved: false, work: s.work };
  if (s.unkCount === 0) return { grid: s.grid, solved: s.verify(), work: s.work };
  // probing with growing line-unknown thresholds
  for (const th of [12, 24, 48, Infinity]) {
    if (s.work > budget * 0.35) break;
    r = probe(s, Math.min(budget * 0.35, s.work + budget * 0.2), 300, th);
    if (r === 'solved') return { grid: s.grid, solved: true, work: s.work };
    if (r === 'contradiction') return { grid: s.grid, solved: false, work: s.work };
  }
  const rootCp = s.checkpoint();
  // DFS with Luby restarts
  for (let restart = 0; restart < LUBY.length; restart++) {
    if (s.work > budget) break;
    s.undo(rootCp);
    const nodeBudget = LUBY[restart]! * 256;
    r = dfs(s, budget, nodeBudget, restart === 0 ? 1 : 0, restart > 0);
    if (r === 'solved') return { grid: s.grid, solved: true, work: s.work };
    if (r === 'contradiction') break; // tree exhausted (should not happen for solvable puzzles)
  }
  s.undo(rootCp);
  // final: probing + long DFS
  if (s.work <= budget) {
    r = probe(s, budget, 2000, Infinity);
    if (r === 'solved') return { grid: s.grid, solved: true, work: s.work };
    if (r !== 'contradiction') {
      r = dfs(s, budget, Infinity, 2, false);
      if (r === 'solved') return { grid: s.grid, solved: true, work: s.work };
    }
  }
  s.undo(rootCp);
  return { grid: s.grid, solved: false, work: s.work };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FIL ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = new Map<string, Puzzle>();
for (const id of ids) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  puzzles.set(id, p);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, new Int8Array(p.w * p.h)));
}
function budgetFor(p: Puzzle): number {
  const area = p.w * p.h;
  if (area <= 900) return 400_000;
  if (area <= 2600) return 2_000_000;
  return 6_000_000;
}
const unsolved: string[] = [];
let totalWork = 0;
for (const id of ids) {
  const p = puzzles.get(id)!;
  const { grid, solved, work } = solvePuzzle(p, budgetFor(p));
  totalWork += work;
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  console.error(`${id} ${p.w}x${p.h} solved=${solved} work=${Math.round(work)}`);
  if (!solved) unsolved.push(id);
}
for (const id of unsolved) {
  const p = puzzles.get(id)!;
  const { grid, solved, work } = solvePuzzle(p, 20_000_000);
  totalWork += work;
  if (solved) writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  console.error(`${id} phase2 solved=${solved} work=${Math.round(work)}`);
}
console.error(`total work=${Math.round(totalWork)}`);
