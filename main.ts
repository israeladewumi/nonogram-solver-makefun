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
let solveGen = 0;
function solveLine(cells: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
  solveGen++;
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

// Zobrist keys for incremental line hashing: zob[pos*3+v], UNK contributes 0.
const zob = new Int32Array(MAXL * 3);
{
  const r = makeRng(987654321);
  for (let pos = 0; pos < MAXL; pos++) {
    zob[pos * 3 + FIL] = (r() * 4294967296) | 0;
    zob[pos * 3 + EMP] = (r() * 4294967296) | 0;
  }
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
  qCount = 0;
  qCap = 0;
  inQueue: Uint8Array;
  work = 0;
  unkCount: number;
  lineUnk: Int32Array;
  lineHash: Int32Array;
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
    this.qCap = this.nLines + 2;
    this.queue = new Int32Array(this.qCap);
    this.inQueue = new Uint8Array(this.nLines);
    this.unkCount = N;
    this.lineUnk = new Int32Array(this.nLines);
    this.lineHash = new Int32Array(this.nLines);
    for (let i = 0; i < this.nLines; i++) this.lineHash[i] = Math.imul(i + 1, 2654435761);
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
      this.queue[this.qTail] = line;
      this.qTail = (this.qTail + 1) % this.qCap;
      this.qCount++;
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
    const row = this.cellRow[cell]!;
    const col = this.cellCol[cell]!;
    this.lineHash[row] = this.lineHash[row]! ^ zob[(cell - row * this.p.w) * 3 + v]!;
    this.lineHash[col] = this.lineHash[col]! ^ zob[row * 3 + v]!;
    this.lineUnk[row]!--;
    this.lineUnk[col]!--;
    this.enqueue(row);
    this.enqueue(col);
    return true;
  }
  checkpoint(): number { return this.trailLen; }
  undo(cp: number): void {
    while (this.trailLen > cp) {
      const cell = this.trail[--this.trailLen]!;
      const v = this.grid[cell]!;
      const row = this.cellRow[cell]!;
      const col = this.cellCol[cell]!;
      this.lineHash[row] = this.lineHash[row]! ^ zob[(cell - row * this.p.w) * 3 + v]!;
      this.lineHash[col] = this.lineHash[col]! ^ zob[row * 3 + v]!;
      this.grid[cell] = UNK;
      this.unkCount++;
      this.lineUnk[row]!++;
      this.lineUnk[col]!++;
    }
    this.qHead = 0;
    this.qTail = 0;
    this.qCount = 0;
    this.inQueue.fill(0);
  }
  // Cached line solve for `line` using scratchIn (already filled). Returns ok; output in scratchOut.
  solveLineCached(line: number): boolean {
    const L = this.lineLens[line]!;
    const cells = this.scratchIn;
    const hash = this.lineHash[line]!;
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
    while (this.qCount > 0) {
      const line = this.queue[this.qHead]!;
      this.qHead = (this.qHead + 1) % this.qCap;
      this.qCount--;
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

// ---- Belief propagation (weighted line DP marginals) ----
const bpF = new Float64Array((MAXK + 1) * (MAXL + 1));
const bpB = new Float64Array((MAXK + 1) * (MAXL + 2));
const bpW1 = new Float64Array(MAXL);
const bpW0 = new Float64Array(MAXL);
const bpPre1 = new Float64Array(MAXL + 1);
const bpPre0 = new Float64Array(MAXL + 1);
const bpCav = new Float64Array(MAXL);
const bpMarg = new Float64Array(MAXL);

// Weighted marginals for one line. cav[i] = cavity log-odds for cell i. fixed cells via s.grid (0 = free).
// Returns false if the line has zero total weight (contradiction under fixed cells).
function bpLineMarginals(s: Solver, line: number, cav: Float64Array, out: Float64Array): boolean {
  const idx = s.lineCells[line]!;
  const L = s.lineLens[line]!;
  const clue = s.lineClues[line]!;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    const g = s.grid[idx[i]!]!;
    if (g === FIL) { bpW1[i] = 1; bpW0[i] = 0; }
    else if (g === EMP) { bpW1[i] = 0; bpW0[i] = 1; }
    else { const pr = Math.min(1 - 1e-9, Math.max(1e-9, 1 / (1 + Math.exp(-cav[i]!)))); bpW1[i] = pr; bpW0[i] = 1 - pr; }
  }
  const W1 = L + 1;
  const W2 = L + 2;
  // prefix products of w0 (for F[0] / B[k] chains) computed cumulatively below.
  bpF[0] = 1;
  for (let i = 1; i <= L; i++) bpF[i] = bpF[i - 1]! * bpW0[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const pb = (j - 1) * W1;
    bpF[base] = 0;
    // sliding block weight: bw(i) = prod w1[i-len..i)
    let bw = 1;
    for (let i = 1; i <= L; i++) {
      let v = bpF[base + i - 1]! * bpW0[i - 1]!;
      const st = i - len;
      if (st >= 0) {
        if (st === 0 || bpW1[st - 1] === 0 || bw === 0) { bw = 1; for (let t = st; t < i; t++) bw *= bpW1[t]!; }
        else bw = bw * bpW1[i - 1]! / bpW1[st - 1]!;
        if (j === 1) v += bpF[st]! * bw;
        else if (st >= 1) v += bpF[pb + st - 1]! * bpW0[st - 1]! * bw;
      }
      bpF[base + i] = v;
    }
  }
  const total = bpF[k * W1 + L]!;
  if (!(total > 0)) return false;
  bpB[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bpB[k * W2 + i] = bpB[k * W2 + i + 1]! * bpW0[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const nb = (j + 1) * W2;
    bpB[base + L] = 0;
    let bw = 1;
    for (let i = L - 1; i >= 0; i--) {
      let v = bpW0[i]! * bpB[base + i + 1]!;
      const e = i + len;
      if (e <= L) {
        if (e === L || bpW1[e] === 0 || bw === 0) { bw = 1; for (let t = i; t < e; t++) bw *= bpW1[t]!; }
        else bw = bw * bpW1[i]! / bpW1[e]!;
        if (j === k - 1) v += bw * bpB[k * W2 + e]!;
        else if (e < L) v += bw * bpW0[e]! * bpB[nb + e + 1]!;
      }
      bpB[base + i] = v;
    }
  }
  for (let i = 0; i < L; i++) out[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    let bw = 1;
    for (let st = 0; st + len <= L; st++) {
      if (st === 0 || bpW1[st - 1] === 0 || bw === 0) { bw = 1; for (let t = st; t < st + len; t++) bw *= bpW1[t]!; }
      else bw = bw * bpW1[st + len - 1]! / bpW1[st - 1]!;
      if (bw === 0) continue;
      const left = j === 0 ? bpF[st]! : st >= 1 ? bpF[j * W1 + st - 1]! * bpW0[st - 1]! : 0;
      if (left === 0) continue;
      const e = st + len;
      const right = j === k - 1 ? bpB[k * W2 + e]! : e < L ? bpW0[e]! * bpB[(j + 1) * W2 + e + 1]! : 0;
      if (right === 0) continue;
      const wgt = (left * bw * right) / total;
      for (let t = st; t < e; t++) out[t] = out[t]! + wgt;
    }
  }
  return true;
}

// Run BP on solver s (its grid holds fixed cells). Returns beliefs (log-odds per cell) or null on contradiction.
// Work is charged to s.work (2 per line marginal). Iterates until maxDelta < 1e-4 or the work cap is hit.
function bpBeliefs(s: Solver, workCap: number, maxIters: number, damp: number, gamma = 0, noiseSeed = 0): Float64Array | null {
  const p = s.p;
  const N = p.w * p.h;
  const msgR = new Float64Array(N);
  const msgC = new Float64Array(N);
  const ext = new Float64Array(N);
  if (noiseSeed !== 0) {
    const rng = makeRng(noiseSeed);
    for (let c = 0; c < N; c++) { msgR[c] = (rng() * 2 - 1) * 1.5; msgC[c] = (rng() * 2 - 1) * 1.5; }
  }
  const rowDirty = new Uint8Array(p.h).fill(1);
  const colDirty = new Uint8Array(p.w).fill(1);
  let lastSat = -1;
  let staleChecks = 0;
  for (let iter = 0; iter < maxIters; iter++) {
    let maxDelta = 0;
    for (let y = 0; y < p.h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      const idx = s.lineCells[y]!;
      for (let i = 0; i < p.w; i++) bpCav[i] = msgC[idx[i]!]! + ext[idx[i]!]!;
      s.work += 2;
      if (!bpLineMarginals(s, y, bpCav, bpMarg)) return null;
      for (let i = 0; i < p.w; i++) {
        const c = idx[i]!;
        if (s.grid[c] !== UNK) continue;
        const pr = Math.min(0.999999, Math.max(1e-6, bpMarg[i]!));
        const nm = Math.log(pr / (1 - pr)) - bpCav[i]!;
        const d = nm - msgR[c]!;
        if (d !== 0) {
          msgR[c] = msgR[c]! + damp * d;
          if (Math.abs(d) > 1e-9) colDirty[c % p.w] = 1;
          if (Math.abs(d) > maxDelta) maxDelta = Math.abs(d);
        }
      }
      if (s.work > workCap) break;
    }
    if (s.work > workCap) break;
    for (let x = 0; x < p.w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      const line = p.h + x;
      const idx = s.lineCells[line]!;
      for (let i = 0; i < p.h; i++) bpCav[i] = msgR[idx[i]!]! + ext[idx[i]!]!;
      s.work += 2;
      if (!bpLineMarginals(s, line, bpCav, bpMarg)) return null;
      for (let i = 0; i < p.h; i++) {
        const c = idx[i]!;
        if (s.grid[c] !== UNK) continue;
        const pr = Math.min(0.999999, Math.max(1e-6, bpMarg[i]!));
        const nm = Math.log(pr / (1 - pr)) - bpCav[i]!;
        const d = nm - msgC[c]!;
        if (d !== 0) {
          msgC[c] = msgC[c]! + damp * d;
          if (Math.abs(d) > 1e-9) rowDirty[Math.floor(c / p.w)] = 1;
          if (Math.abs(d) > maxDelta) maxDelta = Math.abs(d);
        }
      }
      if (s.work > workCap) break;
    }
    if (gamma > 0) {
      const g = gamma * Math.min(1, iter / 80);
      for (let c = 0; c < N; c++) {
        if (s.grid[c] !== UNK) continue;
        const b = msgR[c]! + msgC[c]! + ext[c]!;
        ext[c] = Math.max(-6, Math.min(6, ext[c]! + g * Math.tanh(b / 2)));
      }
    }
    if (maxDelta < 2e-3 && gamma === 0) break;
    if (s.work > workCap) break;
    if (iter >= 150 && iter % 25 === 24) {
      // Early stop when the rounded grid stops satisfying more lines.
      let sat = 0;
      for (let l = 0; l < s.nLines; l++) {
        const idx = s.lineCells[l]!;
        const L = s.lineLens[l]!;
        const cells = new Int8Array(L);
        for (let i = 0; i < L; i++) {
          const c = idx[i]!;
          cells[i] = s.grid[c] !== UNK ? s.grid[c]! : msgR[c]! + msgC[c]! + ext[c]! >= 0 ? FIL : EMP;
        }
        if (s.lineFits(cells, L, s.lineClues[l]!)) sat++;
      }
      s.work += s.nLines;
      if (sat <= lastSat) { staleChecks++; if (staleChecks >= 3) break; }
      else { staleChecks = 0; lastSat = sat; }
    }
  }
  const belief = new Float64Array(N);
  for (let c = 0; c < N; c++) belief[c] = msgR[c]! + msgC[c]! + ext[c]!;
  return belief;
}

// ---- CDCL hybrid: line-DP propagation with explanation reasons + nogood learning ----
// Line solver with DP tables retained for explanations (fwd/bwd globals from solveLine are reused).
function solveLineE(cells: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
  return solveLine(cells, L, clue, out);
}

interface LineEntry {
  pat: Int8Array;
  ok: boolean;
  out: Int8Array;
  reasons: (number[] | null)[] | null;
  conflictReason: number[] | null;
  line: number;
  memoF: (number[] | null)[] | null;
  memoB: (number[] | null)[] | null;
}

let curCells: Int8Array = new Int8Array(0);
let curL = 0;
let curClue: number[] = [];
let curK = 0;
let curW1 = 0;
let curW2 = 0;
let memoF: (number[] | null)[] | null = null;
let memoB: (number[] | null)[] | null = null;

function setCur(cells: Int8Array, L: number, clue: number[]): void {
  curCells = cells;
  curL = L;
  curClue = clue;
  curK = clue.length;
  curW1 = L + 1;
  curW2 = L + 2;
}

function unionArr(a: number[], b: number[]): number[] {
  if (!a.length) return b;
  if (!b.length) return a;
  const set = new Set(a);
  for (const x of b) set.add(x);
  return [...set];
}

function explainFwd(j: number, i: number): number[] {
  const key = j * curW1 + i;
  const hit = memoF![key];
  if (hit) return hit;
  let w: number[] = [];
  if (j === 0) {
    for (let t = 0; t < i; t++) if (curCells[t] === FIL) { w = [t]; break; }
  } else if (i === 0) {
    w = [];
  } else {
    const len = curClue[j - 1]!;
    const wSkip = curCells[i - 1] === FIL ? [i - 1] : explainFwd(j, i - 1);
    const st = i - len;
    let wPlace: number[];
    if (st < 0) wPlace = [];
    else {
      let empPos = -1;
      for (let t = st; t < i; t++) if (curCells[t] === EMP) { empPos = t; break; }
      if (empPos >= 0) wPlace = [empPos];
      else if (j - 1 === 0) wPlace = explainFwd(0, st);
      else if (st === 0) wPlace = [];
      else if (curCells[st - 1] === FIL) wPlace = [st - 1];
      else wPlace = explainFwd(j - 1, st - 1);
    }
    w = unionArr(wSkip, wPlace);
  }
  memoF![key] = w;
  return w;
}

function explainBwd(j: number, i: number): number[] {
  const key = j * curW2 + i;
  const hit = memoB![key];
  if (hit) return hit;
  let w: number[] = [];
  if (j === curK) {
    for (let t = i; t < curL; t++) if (curCells[t] === FIL) { w = [t]; break; }
  } else if (i === curL) {
    w = [];
  } else {
    const len = curClue[j]!;
    const wSkip = curCells[i] === FIL ? [i] : explainBwd(j, i + 1);
    const e = i + len;
    let wPlace: number[];
    if (e > curL) wPlace = [];
    else {
      let empPos = -1;
      for (let t = i; t < e; t++) if (curCells[t] === EMP) { empPos = t; break; }
      if (empPos >= 0) wPlace = [empPos];
      else if (j === curK - 1) wPlace = explainBwd(curK, e);
      else if (e === curL) wPlace = [];
      else if (curCells[e] === FIL) wPlace = [e];
      else wPlace = explainBwd(j + 1, e + 1);
    }
    w = unionArr(wSkip, wPlace);
  }
  memoB![key] = w;
  return w;
}

function explainStartInfeasible(j: number, st: number): number[] {
  const len = curClue[j]!;
  const e = st + len;
  let empPos = -1;
  for (let t = st; t < e; t++) if (curCells[t] === EMP) { empPos = t; break; }
  if (empPos >= 0) return [empPos];
  const leftOk = j === 0 ? fwd[st] === 1 : st >= 1 && curCells[st - 1] !== FIL && fwd[j * curW1 + st - 1] === 1;
  const rightOk = j === curK - 1 ? bwd[curK * curW2 + e] === 1 : e < curL && curCells[e] !== FIL && bwd[(j + 1) * curW2 + e + 1] === 1;
  const leftW = (): number[] => {
    if (j === 0) return explainFwd(0, st);
    if (st === 0) return [];
    if (curCells[st - 1] === FIL) return [st - 1];
    return explainFwd(j, st - 1);
  };
  const rightW = (): number[] => {
    if (j === curK - 1) return explainBwd(curK, e);
    if (e >= curL) return [];
    if (curCells[e] === FIL) return [e];
    return explainBwd(j + 1, e + 1);
  };
  if (!leftOk && !rightOk) { const wl = leftW(); const wr = rightW(); return wl.length <= wr.length ? wl : wr; }
  if (!leftOk) return leftW();
  if (!rightOk) return rightW();
  return [];
}

function explainForced(cPos: number, v: number): number[] {
  if (v === FIL) {
    let w: number[] = [];
    for (let j = 0; j <= curK; j++) {
      const f0 = fwd[j * curW1 + cPos] !== 1;
      const b0 = bwd[j * curW2 + cPos + 1] !== 1;
      if (f0 && b0) { const wf = explainFwd(j, cPos); const wb = explainBwd(j, cPos + 1); w = unionArr(w, wf.length <= wb.length ? wf : wb); }
      else if (f0) w = unionArr(w, explainFwd(j, cPos));
      else w = unionArr(w, explainBwd(j, cPos + 1));
    }
    return w;
  }
  let w: number[] = [];
  for (let j = 0; j < curK; j++) {
    const len = curClue[j]!;
    for (let st = Math.max(0, cPos - len + 1); st <= cPos && st + len <= curL; st++) {
      w = unionArr(w, explainStartInfeasible(j, st));
    }
  }
  return w;
}

class Cdcl {
  s: Solver;
  N: number;
  lineCache = new Map<number, LineEntry>();
  reasonStart: Int32Array;
  reasonLen: Int32Array;
  reasonData: number[] = [];
  reasonEntry: (LineEntry | null)[];
  reasonPos: Int32Array;
  level: Int32Array;
  trailPosOf: Int32Array;
  trailLim: number[] = [];
  decisionLevel = 0;
  cStart: number[] = [];
  cLen: number[] = [];
  cLbd: number[] = [];
  cDeleted: number[] = [];
  cData: number[] = [];
  watchers: number[][];
  binWatch: number[][];
  reasonLitsCache: (number[] | null)[];
  belief: Float64Array;
  lbdWindow: number[] = [];
  lbdWindowSum = 0;
  lbdGlobalSum = 0;
  lastProbe = 0;
  learnt: number[] = [];
  reasonNogood: Int32Array;
  nogoodQhead = 0;
  tablesEntry: LineEntry | null = null;
  tablesGen = -1;
  litsCached: number[] = [];
  lbdStamp: Int32Array;
  lbdGen = 0;
  minInOut: Uint8Array;
  minSeen2: Uint8Array;
  antsScratch: number[] = [];
  activity: Float64Array;
  polarity: Int8Array;
  heap: number[] = [];
  inHeap: Uint8Array;
  heapPos: Int32Array;
  varInc = 1;
  seen: Uint8Array;
  conflicts = 0;
  decisions = 0;
  restarts = 0;
  lastRestart = 0;
  sinceReduce = 0;

  constructor(s: Solver, belief: Float64Array) {
    this.s = s;
    this.N = s.p.w * s.p.h;
    const N = this.N;
    this.reasonStart = new Int32Array(N + 1).fill(-1);
    this.reasonLen = new Int32Array(N + 1);
    this.reasonEntry = new Array<LineEntry | null>(N + 1).fill(null);
    this.reasonPos = new Int32Array(N + 1).fill(-1);
    this.level = new Int32Array(N);
    this.trailPosOf = new Int32Array(N).fill(-1);
    this.watchers = Array.from({ length: N * 2 }, () => []);
    this.binWatch = Array.from({ length: N * 2 }, () => []);
    this.reasonLitsCache = new Array<(number[] | null)>(N + 1).fill(null);
    this.belief = belief;
    this.reasonNogood = new Int32Array(N).fill(-1);
    this.lbdStamp = new Int32Array(N + 1);
    this.minInOut = new Uint8Array(N);
    this.minSeen2 = new Uint8Array(N);
    this.activity = new Float64Array(N);
    this.polarity = new Int8Array(N);
    this.inHeap = new Uint8Array(N);
    this.heapPos = new Int32Array(N);
    this.seen = new Uint8Array(N);
    for (let c = 0; c < N; c++) {
      this.polarity[c] = belief[c]! >= 0 ? 1 : -1;
      this.activity[c] = 1 + Math.abs(belief[c]!);
    }
    for (let v = 0; v < N; v++) this.heapPush(v);
  }

  litTrue(c: number): number { return (c << 1) | (this.s.grid[c] === EMP ? 1 : 0); }
  litVal(l: number): number {
    const g = this.s.grid[l >> 1]!;
    if (g === UNK) return 0;
    return ((l & 1) === 0) === (g === FIL) ? 1 : -1;
  }

  lineEntryCached(line: number): LineEntry {
    const s = this.s;
    const L = s.lineLens[line]!;
    const cells = s.scratchIn;
    const hash = s.lineHash[line]!;
    const hit = this.lineCache.get(hash);
    if (hit && hit.pat.length === L) {
      let same = true;
      for (let i = 0; i < L; i++) if (hit.pat[i] !== cells[i]) { same = false; break; }
      if (same) { s.work += 0.08; return hit; }
    }
    s.work += 1;
    const patCopy = cells.slice(0, L);
    const out = new Int8Array(L);
    setCur(patCopy, L, s.lineClues[line]!);
    const ok = solveLineE(patCopy, L, s.lineClues[line]!, out);
    const entry: LineEntry = { pat: patCopy, ok, out, reasons: null, conflictReason: null, line, memoF: null, memoB: null };
    if (this.lineCache.size > 60000) this.lineCache.clear();
    this.lineCache.set(hash, entry);
    return entry;
  }

  entryTables(entry: LineEntry): void {
    const L = entry.pat.length;
    setCur(entry.pat, L, this.s.lineClues[entry.line]!);
    if (this.tablesEntry !== entry || this.tablesGen !== solveGen) {
      solveLineE(entry.pat, L, this.s.lineClues[entry.line]!, new Int8Array(L));
      this.tablesEntry = entry;
      this.tablesGen = solveGen;
    }
    if (!entry.memoF) {
      const kk = this.s.lineClues[entry.line]!.length;
      entry.memoF = new Array<(number[] | null)>((kk + 1) * (L + 1)).fill(null);
      entry.memoB = new Array<(number[] | null)>((kk + 1) * (L + 2)).fill(null);
    }
    memoF = entry.memoF;
    memoB = entry.memoB;
  }

  entryCellReason(entry: LineEntry, pos: number): number[] {
    if (!entry.reasons) entry.reasons = new Array<(number[] | null)>(entry.pat.length).fill(null);
    const hit = entry.reasons[pos];
    if (hit) return hit;
    this.entryTables(entry);
    const r = explainForced(pos, entry.out[pos]!);
    entry.reasons[pos] = r;
    return r;
  }

  entryConflictReason(entry: LineEntry): number[] {
    if (entry.conflictReason) return entry.conflictReason;
    this.entryTables(entry);
    const r = explainFwd(curK, curL);
    entry.conflictReason = r;
    return r;
  }

  recordReason1(tp: number, a: number): void {
    this.reasonEntry[tp] = null;
    this.reasonStart[tp] = this.reasonData.length;
    this.reasonLen[tp] = 1;
    this.reasonData.push(a);
  }

  // Record antecedent cells lits[from..to) >> 1 without building a temp array.
  recordReasonLits(tp: number, lits: number[], from: number, to: number): void {
    this.reasonEntry[tp] = null;
    this.reasonStart[tp] = this.reasonData.length;
    this.reasonLen[tp] = to - from;
    for (let t = from; t < to; t++) this.reasonData.push(lits[t]! >> 1);
  }

  // Returns null, or a conflict descriptor.
  linePropagate(): { contraEntry: LineEntry; contraPos?: number } | null {
    const s = this.s;
    while (s.qCount > 0) {
      const line = s.queue[s.qHead]!;
      s.qHead = (s.qHead + 1) % s.qCap;
      s.qCount--;
      s.inQueue[line] = 0;
      const idx = s.lineCells[line]!;
      const L = s.lineLens[line]!;
      for (let i = 0; i < L; i++) s.scratchIn[i] = s.grid[idx[i]!]!;
      const entry = this.lineEntryCached(line);
      if (!entry.ok) return { contraEntry: entry };
      for (let i = 0; i < L; i++) {
        const want = entry.out[i]!;
        if (want !== UNK && s.scratchIn[i] === UNK) {
          const tp = s.trailLen;
          if (!s.setCell(idx[i]!, want)) return { contraEntry: entry, contraPos: i };
          this.level[idx[i]!] = this.decisionLevel;
          this.trailPosOf[idx[i]!] = tp;
          this.reasonEntry[tp] = entry;
          this.reasonPos[tp] = i;
          this.reasonStart[tp] = -2;
        }
      }
    }
    return null;
  }

  addNogood(lits: number[], lbd: number): number {
    const ci = this.cStart.length;
    this.cStart.push(this.cData.length);
    this.cLen.push(lits.length);
    this.cLbd.push(lbd);
    this.cDeleted.push(0);
    for (const l of lits) this.cData.push(l);
    if (lits.length === 2) { this.binWatch[lits[0]!]!.push(lits[1]!); this.binWatch[lits[1]!]!.push(lits[0]!); }
    else if (lits.length > 2) { this.watchers[lits[0]!]!.push(ci); this.watchers[lits[1]!]!.push(ci); }
    this.learnt.push(ci);
    return ci;
  }

  nogoodPropagate(): { nogood: number } | { binLits: number[] } | null {
    const s = this.s;
    while (this.nogoodQhead < s.trailLen) {
      const cell = s.trail[this.nogoodQhead++]!;
      const falseLit = this.litTrue(cell) ^ 1;
      const bw = this.binWatch[falseLit]!;
      for (let bi = 0; bi < bw.length; bi++) {
        const q = bw[bi]!;
        const val = this.litVal(q);
        if (val === -1) { this.nogoodQhead = s.trailLen; return { binLits: [falseLit, q] }; }
        if (val === 0) {
          const vc = q >> 1;
          const tp = s.trailLen;
          if (!s.setCell(vc, (q & 1) === 0 ? FIL : EMP)) { this.nogoodQhead = s.trailLen; return { binLits: [falseLit, q] }; }
          this.level[vc] = this.decisionLevel;
          this.trailPosOf[vc] = tp;
          this.recordReason1(tp, falseLit >> 1);
        }
      }
      const ws = this.watchers[falseLit]!;
      let i = 0;
      let j = 0;
      while (i < ws.length) {
        const ci = ws[i]!;
        if (this.cDeleted[ci]) { i++; continue; }
        const st = this.cStart[ci]!;
        const ln = this.cLen[ci]!;
        let w0 = this.cData[st]!;
        let w1 = this.cData[st + 1]!;
        if (w0 === falseLit) { this.cData[st] = w1; this.cData[st + 1] = w0; w0 = w1; w1 = falseLit; }
        if (this.litVal(w0) === 1) { ws[j++] = ci; i++; continue; }
        let found = false;
        for (let t = 2; t < ln; t++) {
          if (this.litVal(this.cData[st + t]!) !== -1) {
            const tmp = this.cData[st + 1]!;
            this.cData[st + 1] = this.cData[st + t]!;
            this.cData[st + t] = tmp;
            this.watchers[this.cData[st + 1]!]!.push(ci);
            found = true;
            break;
          }
        }
        if (found) { i++; continue; }
        ws[j++] = ci;
        i++;
        if (this.litVal(w0) === -1) {
          this.nogoodQhead = s.trailLen;
          while (i < ws.length) ws[j++] = ws[i++]!;
          ws.length = j;
          return { nogood: ci };
        }
        const vc = w0 >> 1;
        const tp = s.trailLen;
        if (!s.setCell(vc, (w0 & 1) === 0 ? FIL : EMP)) {
          this.nogoodQhead = s.trailLen;
          while (i < ws.length) ws[j++] = ws[i++]!;
          ws.length = j;
          return { nogood: ci };
        }
        this.level[vc] = this.decisionLevel;
        this.trailPosOf[vc] = tp;
        this.reasonNogood[vc] = ci;
        this.recordReasonLits(tp, this.cData, st + 1, st + ln);
      }
      ws.length = j;
    }
    return null;
  }

  propagateAll(): { contraEntry: LineEntry; contraPos?: number } | { nogood: number } | { binLits: number[] } | null {
    while (true) {
      const c1 = this.linePropagate();
      if (c1) return c1;
      const before = this.s.trailLen;
      const c2 = this.nogoodPropagate();
      if (c2) return c2;
      if (this.s.trailLen === before) return null;
    }
  }

  heapUp(i0: number): void {
    const v = this.heap[i0]!;
    let i = i0;
    while (i > 0) {
      const par = (i - 1) >> 1;
      if (this.activity[this.heap[par]!]! >= this.activity[v]!) break;
      this.heap[i] = this.heap[par]!;
      this.heapPos[this.heap[i]!] = i;
      i = par;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapDown(i0: number): void {
    const v = this.heap[i0]!;
    const n = this.heap.length;
    let i = i0;
    while (true) {
      const l = 2 * i + 1;
      const r = l + 1;
      let best = i;
      if (l < n && this.activity[this.heap[l]!]! > this.activity[v]!) best = l;
      if (r < n && this.activity[this.heap[r]!]! > this.activity[this.heap[best]!]!) best = r;
      if (best === i) break;
      this.heap[i] = this.heap[best]!;
      this.heapPos[this.heap[i]!] = i;
      i = best;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapPush(v: number): void {
    if (this.inHeap[v]) return;
    this.inHeap[v] = 1;
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapUp(this.heap.length - 1);
  }
  heapPop(): number {
    const top = this.heap[0]!;
    const last = this.heap.pop()!;
    this.inHeap[top] = 0;
    if (this.heap.length) { this.heap[0] = last; this.heapPos[last] = 0; this.heapDown(0); }
    return top;
  }
  heapUpdate(v: number): void { if (this.inHeap[v]) this.heapUp(this.heapPos[v]!); }
  varBump(v: number): void {
    this.activity[v] = this.activity[v]! + this.varInc;
    this.heapUpdate(v);
    if (this.activity[v]! > 1e100) {
      for (let i = 0; i < this.N; i++) this.activity[i] = this.activity[i]! * 1e-100;
      this.varInc *= 1e-100;
    }
  }

  // Antecedent cells for the implication at trail position tp. Returns a scratch
  // array reused by the next call; callers must consume it immediately.
  reasonAntecedents(tp: number): number[] {
    const ants = this.antsScratch;
    ants.length = 0;
    const entry = this.reasonEntry[tp];
    if (entry) {
      const idx = this.s.lineCells[entry.line]!;
      const r = this.entryCellReason(entry, this.reasonPos[tp]!);
      for (const pos of r) ants.push(idx[pos]!);
      return ants;
    }
    const st = this.reasonStart[tp]!;
    const ln = this.reasonLen[tp]!;
    for (let t = 0; t < ln; t++) ants.push(this.reasonData[st + t]!);
    return ants;
  }

  reasonClauseLits(tp: number): number[] {
    const cached = this.reasonLitsCache[tp];
    if (cached) return cached;
    const cell = this.s.trail[tp]!;
    const lits = [this.litTrue(cell)];
    for (const a of this.reasonAntecedents(tp)) lits.push(this.litTrue(a) ^ 1);
    this.reasonLitsCache[tp] = lits;
    this.litsCached.push(tp);
    return lits;
  }

  analyze(conflict: { contraEntry: LineEntry; contraPos?: number } | { nogood: number } | { binLits: number[] }): { lits: number[]; lbd: number } {
    const s = this.s;
    let conflLits: number[];
    if ('binLits' in conflict) {
      conflLits = conflict.binLits.slice();
    } else if ('nogood' in conflict) {
      const st = this.cStart[conflict.nogood]!;
      conflLits = this.cData.slice(st, st + this.cLen[conflict.nogood]!);
    } else {
      const entry = conflict.contraEntry;
      const idx = s.lineCells[entry.line]!;
      const ants = conflict.contraPos !== undefined ? this.entryCellReason(entry, conflict.contraPos) : this.entryConflictReason(entry);
      conflLits = ants.map((pos) => this.litTrue(idx[pos]!) ^ 1);
      if (conflict.contraPos !== undefined) conflLits.push(this.litTrue(idx[conflict.contraPos]!) ^ 1);
    }
    let curLevel = 0;
    for (const l of conflLits) curLevel = Math.max(curLevel, this.level[l >> 1]!);
    const out: number[] = [0];
    let idx = s.trailLen - 1;
    let pathC = 0;
    let p = -1;
    if (this.lbdGen > 1_000_000_000) { this.lbdStamp.fill(0); this.lbdGen = 0; }
    const lbdGen = ++this.lbdGen;
    let lbd = 0;
    do {
      for (let t = p === -1 ? 0 : 1; t < conflLits.length; t++) {
        const q = conflLits[t]!;
        const v = q >> 1;
        if (!this.seen[v] && this.level[v]! > 0) {
          this.varBump(v);
          this.seen[v] = 1;
          if (this.lbdStamp[this.level[v]!] !== lbdGen) { this.lbdStamp[this.level[v]!] = lbdGen; lbd++; }
          if (this.level[v]! >= curLevel) pathC++;
          else out.push(q);
        }
      }
      while (idx >= 0 && !this.seen[s.trail[idx]!]) idx--;
      if (idx < 0) break;
      p = s.trail[idx--]!;
      this.seen[p] = 0;
      pathC--;
      conflLits = this.reasonStart[idx + 1] !== -1 ? this.reasonClauseLits(idx + 1) : [];
      if (this.reasonStart[idx + 1] === -1) break;
    } while (pathC > 0);
    out[0] = this.litTrue(p) ^ 1;
    for (const l of out) this.seen[l >> 1] = 0;
    // recursive minimization
    const inOut = this.minInOut;
    const seen2 = this.minSeen2;
    for (const l of out) inOut[l >> 1] = 1;
    const redundant = (lit0: number): boolean => {
      const stack = [lit0];
      const touched: number[] = [];
      while (stack.length) {
        const l = stack.pop()!;
        const v = l >> 1;
        const tp = this.trailPosOf[v]!;
        if (tp < 0 || this.reasonStart[tp] === -1) { for (const t of touched) seen2[t] = 0; return false; }
        const ants = this.reasonAntecedents(tp);
        for (const a of ants) {
          if (!seen2[a]) {
            if (this.level[a] === 0) continue;
            if (inOut[a]) { seen2[a] = 1; touched.push(a); }
            else if (this.reasonStart[this.trailPosOf[a]!] !== -1) { seen2[a] = 1; touched.push(a); stack.push(this.litTrue(a)); }
            else { for (const t2 of touched) seen2[t2] = 0; return false; }
          }
        }
      }
      for (const t of touched) seen2[t] = 0;
      return true;
    };
    const minimized = [out[0]!];
    for (let i = 1; i < out.length; i++) if (!redundant(out[i]!)) minimized.push(out[i]!);
    for (const l of out) inOut[l >> 1] = 0;
    return { lits: minimized, lbd };
  }

  cancelUntil(lvl: number): void {
    if (this.decisionLevel <= lvl) return;
    const target = this.trailLim[lvl]!;
    const s = this.s;
    for (let i = s.trailLen - 1; i >= target; i--) {
      const cell = s.trail[i]!;
      this.polarity[cell] = s.grid[cell] === FIL ? 1 : -1;
      this.heapPush(cell);
      this.trailPosOf[cell] = -1;
      this.reasonNogood[cell] = -1;
    }
    s.undo(target);
    const lc = this.litsCached;
    let w = 0;
    for (let i = 0; i < lc.length; i++) {
      const tp = lc[i]!;
      if (tp >= target) this.reasonLitsCache[tp] = null;
      else lc[w++] = tp;
    }
    lc.length = w;
    this.nogoodQhead = s.trailLen;
    this.trailLim.length = lvl;
    this.decisionLevel = lvl;
  }

  reduceDB(): void {
    const cand = this.learnt.filter((ci) => !this.cDeleted[ci]);
    cand.sort((a, b) => (this.cLbd[a]! - this.cLbd[b]!) || (this.cLen[a]! - this.cLen[b]!));
    const keep = Math.floor(cand.length / 2);
    for (let i = keep; i < cand.length; i++) {
      const ci = cand[i]!;
      if (this.cLbd[ci]! <= 3) continue;
      const v = this.cData[this.cStart[ci]!]! >> 1;
      if (this.s.grid[v] !== UNK && this.reasonNogood[v] === ci) continue;
      this.cDeleted[ci] = 1;
    }
  }

  // Run CDCL until solved or work exceeds workCap. Returns 'solved' | 'unsat' | 'budget'.
  run(workCap: number): string {
    const s = this.s;
    while (s.work < workCap) {
      const conflict = this.propagateAll();
      if (conflict) {
        this.conflicts++;
        this.sinceReduce++;
        s.work += 30;
        if (this.decisionLevel === 0) return 'unsat';
        const { lits, lbd } = this.analyze(conflict);
        this.varInc *= 1.0526;
        let backLevel = 0;
        if (lits.length > 1) {
          let maxI = 1;
          for (let i = 2; i < lits.length; i++) if (this.level[lits[i]! >> 1]! > this.level[lits[maxI]! >> 1]!) maxI = i;
          const tmp = lits[1]!;
          lits[1] = lits[maxI]!;
          lits[maxI] = tmp;
          backLevel = this.level[lits[1]! >> 1]!;
        }
        this.cancelUntil(backLevel);
        s.work += 2 * lits.length;
        const ci = this.addNogood(lits, lbd);
        const vc = lits[0]! >> 1;
        const tp = s.trailLen;
        if (!s.setCell(vc, (lits[0]! & 1) === 0 ? FIL : EMP)) return 'unsat';
        this.level[vc] = this.decisionLevel;
        this.trailPosOf[vc] = tp;
        this.reasonNogood[vc] = ci;
        this.recordReasonLits(tp, lits, 1, lits.length);
        if (this.sinceReduce >= 1000 && this.learnt.length > 3000) { this.reduceDB(); this.sinceReduce = 0; }
        this.lbdWindow.push(lbd);
        this.lbdWindowSum += lbd;
        this.lbdGlobalSum += lbd;
        if (this.lbdWindow.length > 100) this.lbdWindowSum -= this.lbdWindow.shift()!;
        if (this.lbdWindow.length >= 100 && this.conflicts - this.lastRestart >= 100) {
          const recentAvg = this.lbdWindowSum / this.lbdWindow.length;
          const globalAvg = this.lbdGlobalSum / Math.max(1, this.conflicts);
          if (recentAvg > 1.15 * globalAvg) {
            this.cancelUntil(0);
            this.restarts++;
            this.lastRestart = this.conflicts;
            if (this.conflicts - this.lastProbe >= 3000 && s.work < workCap) {
              this.lastProbe = this.conflicts;
              const pr = this.probePhase(250, workCap);
              if (pr !== 'stuck') return pr;
            }
          }
        }
      } else {
        if (s.unkCount === 0) return s.verify() ? 'solved' : 'unsat';
        let v = -1;
        while (this.heap.length) {
          const cand = this.heapPop();
          if (s.grid[cand] === UNK) { v = cand; break; }
        }
        if (v === -1) return s.verify() ? 'solved' : 'unsat';
        this.decisions++;
        s.work += 1;
        this.trailLim.push(s.trailLen);
        this.decisionLevel++;
        const tp = s.trailLen;
        if (!s.setCell(v, this.polarity[v] === 1 ? FIL : EMP)) return 'unsat';
        this.level[v] = this.decisionLevel;
        this.trailPosOf[v] = tp;
        this.reasonStart[tp] = -1;
        this.reasonLen[tp] = 0;
        this.reasonEntry[tp] = null;
      }
    }
    return 'budget';
  }

  // Assign a cell as a decision (used for BP decimation batches).
  decide(cell: number, val: number): boolean {
    const s = this.s;
    if (s.grid[cell] !== UNK) return s.grid[cell] === val;
    this.trailLim.push(s.trailLen);
    this.decisionLevel++;
    const tp = s.trailLen;
    if (!s.setCell(cell, val)) return false;
    this.level[cell] = this.decisionLevel;
    this.trailPosOf[cell] = tp;
    this.reasonStart[tp] = -1;
    this.reasonLen[tp] = 0;
    this.reasonEntry[tp] = null;
    return true;
  }

  // Failed-literal probing at level 0 on the most uncertain cells. Returns 'solved' | 'unsat' | 'stuck'.
  probePhase(maxProbes: number, workCap: number): string {
    const s = this.s;
    if (this.decisionLevel !== 0) this.cancelUntil(0);
    let conflict = this.propagateAll();
    if (conflict) {
      if (this.decisionLevel === 0) return 'unsat';
    }
    const cand: number[] = [];
    for (let c = 0; c < this.N; c++) if (s.grid[c] === UNK) cand.push(c);
    cand.sort((a, b) => Math.abs(this.belief[a]!) - Math.abs(this.belief[b]!));
    let probes = 0;
    for (const cell of cand) {
      if (probes >= maxProbes || s.work >= workCap) break;
      if (s.grid[cell] !== UNK) continue;
      probes++;
      s.work += 4;
      // trial FIL
      this.decide(cell, FIL);
      conflict = this.propagateAll();
      let filChanges: Map<number, number> | null = null;
      if (conflict) {
        this.conflicts++;
        s.work += 30;
        const { lits, lbd } = this.analyze(conflict);
        this.varInc *= 1.0526;
        this.cancelUntil(0);
        const ci = this.addNogood(lits, lbd);
        const vc = lits[0]! >> 1;
        const tp = s.trailLen;
        if (!s.setCell(vc, (lits[0]! & 1) === 0 ? FIL : EMP)) return 'unsat';
        this.level[vc] = 0;
        this.trailPosOf[vc] = tp;
        this.reasonNogood[vc] = ci;
        this.recordReasonLits(tp, lits, 1, lits.length);
        conflict = this.propagateAll();
        if (conflict) return 'unsat';
        if (s.unkCount === 0) return s.verify() ? 'solved' : 'unsat';
        continue;
      }
      filChanges = new Map();
      for (let t = this.trailLim[0]!; t < s.trailLen; t++) { const c2 = s.trail[t]!; filChanges.set(c2, s.grid[c2]!); }
      this.cancelUntil(0);
      // trial EMP
      this.decide(cell, EMP);
      conflict = this.propagateAll();
      if (conflict) {
        this.conflicts++;
        s.work += 30;
        const { lits, lbd } = this.analyze(conflict);
        this.varInc *= 1.0526;
        this.cancelUntil(0);
        const ci = this.addNogood(lits, lbd);
        const vc = lits[0]! >> 1;
        const tp = s.trailLen;
        if (!s.setCell(vc, (lits[0]! & 1) === 0 ? FIL : EMP)) return 'unsat';
        this.level[vc] = 0;
        this.trailPosOf[vc] = tp;
        this.reasonNogood[vc] = ci;
        this.recordReasonLits(tp, lits, 1, lits.length);
        conflict = this.propagateAll();
        if (conflict) return 'unsat';
        if (s.unkCount === 0) return s.verify() ? 'solved' : 'unsat';
        continue;
      }
      // intersection: cells set identically in both trials are implied facts
      const inter: [number, number][] = [];
      for (let t = this.trailLim[0]!; t < s.trailLen; t++) {
        const c2 = s.trail[t]!;
        if (filChanges.has(c2) && filChanges.get(c2) === s.grid[c2]) inter.push([c2, s.grid[c2]!]);
      }
      this.cancelUntil(0);
      for (const [c2, v] of inter) {
        if (s.grid[c2] !== UNK) continue;
        const tp = s.trailLen;
        if (!s.setCell(c2, v)) return 'unsat';
        this.level[c2] = 0;
        this.trailPosOf[c2] = tp;
        this.reasonStart[tp] = -1;
        this.reasonLen[tp] = 0;
        this.reasonEntry[tp] = null;
      }
      if (inter.length) {
        conflict = this.propagateAll();
        if (conflict) return 'unsat';
        if (s.unkCount === 0) return s.verify() ? 'solved' : 'unsat';
      }
    }
    return 'stuck';
  }

  // Re-seed polarity/activity from a near-solution assignment (local-search best):
  // decisions follow the assignment; cells in its violated lines get boosted activity.
  reseedAssign(assign: Int8Array): void {
    const s = this.s;
    const viol = new Uint8Array(s.nLines);
    for (let l = 0; l < s.nLines; l++) {
      const idx = s.lineCells[l]!;
      const L = s.lineLens[l]!;
      for (let i = 0; i < L; i++) lsCells[i] = assign[idx[i]!]!;
      if (lineMinFlips(lsCells, L, s.lineClues[l]!) > 0) viol[l] = 1;
    }
    for (let c = 0; c < this.N; c++) {
      if (s.grid[c] !== UNK) continue;
      this.polarity[c] = assign[c] === FIL ? 1 : -1;
      const boost = viol[s.cellRow[c]!] || viol[s.cellCol[c]!] ? 6 : 0;
      const seeded = 1 + boost + Math.abs(this.belief[c]!) * 0.1;
      if (seeded > this.activity[c]!) this.activity[c] = seeded;
    }
    this.heap.length = 0;
    this.inHeap.fill(0);
    for (let v = 0; v < this.N; v++) if (s.grid[v] === UNK) this.heapPush(v);
  }

  // Like reseedAssign but overwrites activity (diversity attempt).
  reseedAssignOverwrite(assign: Int8Array): void {
    const s = this.s;
    const viol = new Uint8Array(s.nLines);
    for (let l = 0; l < s.nLines; l++) {
      const idx = s.lineCells[l]!;
      const L = s.lineLens[l]!;
      for (let i = 0; i < L; i++) lsCells[i] = assign[idx[i]!]!;
      if (lineMinFlips(lsCells, L, s.lineClues[l]!) > 0) viol[l] = 1;
    }
    for (let c = 0; c < this.N; c++) {
      if (s.grid[c] !== UNK) continue;
      this.polarity[c] = assign[c] === FIL ? 1 : -1;
      const boost = viol[s.cellRow[c]!] || viol[s.cellCol[c]!] ? 6 : 0;
      this.activity[c] = (1 + boost + Math.abs(this.belief[c]!) * 0.1) * this.varInc;
    }
    this.heap.length = 0;
    this.inHeap.fill(0);
    for (let v = 0; v < this.N; v++) if (s.grid[v] === UNK) this.heapPush(v);
  }

  // Re-seed phases/activity from new beliefs (keeps learnt clauses and current decisions).
  reseed(belief: Float64Array): void {
    this.belief = belief;
    for (let c = 0; c < this.N; c++) {
      if (this.s.grid[c] === UNK) {
        if (Math.abs(belief[c]!) > 1.5) this.polarity[c] = belief[c]! >= 0 ? 1 : -1;
        const seeded = 1 + Math.abs(belief[c]!);
        if (seeded > this.activity[c]!) this.activity[c] = seeded;
      }
    }
    this.heap.length = 0;
    this.inHeap.fill(0);
    for (let v = 0; v < this.N; v++) if (this.s.grid[v] === UNK) this.heapPush(v);
  }
}

// ---- Local search repair: min-conflicts on per-line min-flip cost, seeded from BP rounding ----
// Cost of a line = min cell flips to make it satisfy its clue (DP). Total cost 0 <=> solved.
// Moves flip one cell in a violated line, choosing the flip with the best cost delta
// (WalkSAT noise + tabu + restarts). All randomness from the solver's seeded RNG; work-charged.
const lsPrev = new Float64Array(MAXL + 1);
const lsCur = new Float64Array(MAXL + 1);
const lsEmp = new Int16Array(MAXL + 1);
const lsFil = new Int16Array(MAXL + 1);
const lsCells = new Int8Array(MAXL);

function lineMinFlips(cells: Int8Array, L: number, clue: number[]): number {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    const c = cells[i]!;
    lsEmp[i + 1] = lsEmp[i]! + (c === EMP ? 1 : 0);
    lsFil[i + 1] = lsFil[i]! + (c === FIL ? 1 : 0);
  }
  let prev = lsPrev;
  let cur = lsCur;
  for (let i = 0; i <= L; i++) prev[i] = lsFil[i]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    cur[0] = 1e9;
    for (let i = 1; i <= L; i++) {
      let v = cur[i - 1]! + (cells[i - 1] === FIL ? 1 : 0);
      const st = i - len;
      if (st >= 0) {
        const blockCost = lsEmp[i]! - lsEmp[st]!;
        if (j === 1) { const cand = prev[st]! + blockCost; if (cand < v) v = cand; }
        else if (st >= 1) { const cand = prev[st - 1]! + (cells[st - 1] === FIL ? 1 : 0) + blockCost; if (cand < v) v = cand; }
      }
      cur[i] = v;
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[L]!;
}

// Min-flip pattern for a line: writes the closest clue-satisfying pattern into out,
// respecting fixed cells (INF cost for forbidden values).
const patDP = new Float64Array((MAXK + 1) * (MAXL + 1));
const patCostF = new Float64Array(MAXL + 1);
const patCostE = new Float64Array(MAXL + 1);
function linePattern(cells: Int8Array, fixed: Int8Array, L: number, clue: number[], out: Int8Array): number {
  const k = clue.length;
  const INF = 1e6;
  for (let i = 0; i < L; i++) {
    const f = fixed[i]!;
    patCostF[i + 1] = patCostF[i]! + (f !== UNK ? (f === FIL ? 0 : INF) : cells[i] === FIL ? 0 : 1);
    patCostE[i + 1] = patCostE[i]! + (f !== UNK ? (f === EMP ? 0 : INF) : cells[i] === EMP ? 0 : 1);
  }
  const W = L + 1;
  for (let i = 0; i <= L; i++) patDP[i] = patCostE[i]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const pb = (j - 1) * W;
    patDP[base] = INF;
    for (let i = 1; i <= L; i++) {
      let v = patDP[base + i - 1]! + (patCostE[i]! - patCostE[i - 1]!);
      const st = i - len;
      if (st >= 0) {
        const blockCost = patCostF[i]! - patCostF[st]!;
        if (j === 1) v = Math.min(v, patDP[st]! + blockCost);
        else if (st >= 1) v = Math.min(v, patDP[pb + st - 1]! + (patCostE[st]! - patCostE[st - 1]!) + blockCost);
      }
      patDP[base + i] = v;
    }
  }
  let j = k;
  let i = L;
  while (j > 0) {
    const len = clue[j - 1]!;
    const base = j * W;
    const pb = (j - 1) * W;
    const st = i - len;
    let placed = false;
    if (st >= 0) {
      const blockCost = patCostF[i]! - patCostF[st]!;
      const cand = j === 1 ? patDP[st]! + blockCost : st >= 1 ? patDP[pb + st - 1]! + (patCostE[st]! - patCostE[st - 1]!) + blockCost : INF;
      if (cand === patDP[base + i]) {
        for (let t = st; t < i; t++) out[t] = FIL;
        if (j > 1) { out[st - 1] = EMP; i = st - 1; } else i = st;
        j--;
        placed = true;
      }
    }
    if (!placed) { out[i - 1] = EMP; i--; }
  }
  while (i > 0) { out[i - 1] = EMP; i--; }
  return patDP[k * W + L]!;
}

class LocalSearch {
  s: Solver;
  belief: Float64Array;
  cur: Int8Array;
  lineCost: Float64Array;
  total = 0;
  best = Infinity;
  bestAssign: Int8Array;
  tabu: Int32Array;
  move = 0;
  sinceImprove = 0;
  restarts = 0;
  strong = false;
  temp = 0.7;
  patOut = new Int8Array(MAXL);
  patFixed = new Int8Array(MAXL);
  viol: number[] = [];

  constructor(s: Solver, belief: Float64Array) {
    this.s = s;
    this.belief = belief;
    const N = s.p.w * s.p.h;
    this.cur = new Int8Array(N);
    this.bestAssign = new Int8Array(N);
    this.tabu = new Int32Array(N).fill(-1000);
    this.lineCost = new Float64Array(s.nLines);
    this.resetFromBelief(0);
  }

  lineCostOf(line: number): number {
    const idx = this.s.lineCells[line]!;
    const L = this.s.lineLens[line]!;
    for (let i = 0; i < L; i++) lsCells[i] = this.cur[idx[i]!]!;
    this.s.work += 1;
    return lineMinFlips(lsCells, L, this.s.lineClues[line]!);
  }

  resetFromBelief(noise: number): void {
    const s = this.s;
    const N = s.p.w * s.p.h;
    for (let c = 0; c < N; c++) {
      if (s.grid[c] !== UNK) this.cur[c] = s.grid[c]!;
      else {
        let v = this.belief[c]! >= 0 ? FIL : EMP;
        if (noise > 0 && s.rng() < noise) v = v === FIL ? EMP : FIL;
        this.cur[c] = v;
      }
    }
    this.total = 0;
    for (let l = 0; l < s.nLines; l++) { this.lineCost[l] = this.lineCostOf(l); this.total += this.lineCost[l]!; }
    if (this.total < this.best) { this.best = this.total; this.bestAssign.set(this.cur); }
    this.sinceImprove = 0;
  }

  perturb(flips: number): void {
    const s = this.s;
    this.cur.set(this.bestAssign);
    this.total = 0;
    for (let l = 0; l < s.nLines; l++) { this.lineCost[l] = this.lineCostOf(l); this.total += this.lineCost[l]!; }
    for (let f = 0; f < flips; f++) {
      this.collectViol();
      if (!this.viol.length) break;
      const line = this.viol[Math.floor(s.rng() * this.viol.length)]!;
      const idx = s.lineCells[line]!;
      const L = s.lineLens[line]!;
      for (let tries = 0; tries < 8; tries++) {
        const c = idx[Math.floor(s.rng() * L)]!;
        if (s.grid[c] === UNK) { this.applyFlip(c); break; }
      }
    }
    this.sinceImprove = 0;
  }

  collectViol(): void {
    this.viol.length = 0;
    for (let l = 0; l < this.s.nLines; l++) if (this.lineCost[l]! > 0) this.viol.push(l);
  }

  applyFlip(c: number): void {
    const s = this.s;
    this.cur[c] = this.cur[c] === FIL ? EMP : FIL;
    const r = s.cellRow[c]!;
    const col = s.cellCol[c]!;
    const nr = this.lineCostOf(r);
    const nc = this.lineCostOf(col);
    this.total += nr - this.lineCost[r]! + nc - this.lineCost[col]!;
    this.lineCost[r] = nr;
    this.lineCost[col] = nc;
    this.tabu[c] = this.move;
  }

  // Recompute all line costs from scratch; true iff total cost is really 0.
  checkSolved(): boolean {
    this.total = 0;
    for (let l = 0; l < this.s.nLines; l++) { this.lineCost[l] = this.lineCostOf(l); this.total += this.lineCost[l]!; }
    return this.total === 0;
  }

  // Cost delta of flipping cell c (does not apply), plus a belief-guided score:
  // flipping toward the BP-believed value scores lower (preferred on plateaus).
  flipDelta(c: number): { delta: number; score: number } {
    const s = this.s;
    const r = s.cellRow[c]!;
    const col = s.cellCol[c]!;
    const before = this.lineCost[r]! + this.lineCost[col]!;
    this.cur[c] = this.cur[c] === FIL ? EMP : FIL;
    const delta = this.lineCostOf(r) + this.lineCostOf(col) - before;
    this.cur[c] = this.cur[c] === FIL ? EMP : FIL;
    const b = this.belief[c]!;
    const toward = (this.cur[c] === FIL) !== (b >= 0);
    const score = delta * 50 + (toward ? -Math.min(Math.abs(b), 6) : Math.min(Math.abs(b), 6));
    return { delta, score };
  }

  // Best flip (by score) among UNK cells of the given lines. Returns [cell, delta, score] or null.
  bestFlipIn(lines: number[], ignoreTabu: boolean): [number, number, number] | null {
    const s = this.s;
    let bestDelta = Infinity;
    let bestScore = Infinity;
    let bestList: number[] = [];
    for (const line of lines) {
      const idx = s.lineCells[line]!;
      const L = s.lineLens[line]!;
      for (let i = 0; i < L; i++) {
        const c = idx[i]!;
        if (s.grid[c] !== UNK) continue;
        const { delta, score } = this.flipDelta(c);
        if (!ignoreTabu && this.move - this.tabu[c]! <= 20 && this.total + delta >= this.best) continue;
        if (score < bestScore) { bestScore = score; bestDelta = delta; bestList = [c]; }
        else if (score === bestScore) bestList.push(c);
      }
    }
    if (!bestList.length) return null;
    return [bestList[Math.floor(s.rng() * bestList.length)]!, bestDelta, bestScore];
  }

  // At a single-flip local minimum: search a pair (a,b) with combined delta < 0.
  // On success both flips are applied and true is returned.
  tryPair(line: number): boolean {
    const s = this.s;
    const idx = s.lineCells[line]!;
    const L = s.lineLens[line]!;
    const cands: { c: number; delta: number; score: number }[] = [];
    for (let i = 0; i < L; i++) {
      const c = idx[i]!;
      if (s.grid[c] !== UNK) continue;
      const { delta, score } = this.flipDelta(c);
      cands.push({ c, delta, score });
    }
    cands.sort((a, b) => a.score - b.score);
    for (const { c: a, delta: da } of cands.slice(0, 3)) {
      this.applyFlip(a);
      const bf = this.bestFlipIn([line, s.cellRow[a]!, s.cellCol[a]!], true);
      if (bf && da + bf[1] < 0) {
        this.applyFlip(bf[0]);
        return true;
      }
      this.applyFlip(a);
    }
    return false;
  }

  syncFixed(): void {
    const s = this.s;
    let changed = false;
    for (let c = 0; c < s.p.w * s.p.h; c++) {
      if (s.grid[c] !== UNK && this.cur[c] !== s.grid[c]) { this.cur[c] = s.grid[c]!; changed = true; }
    }
    if (changed) {
      this.total = 0;
      for (let l = 0; l < s.nLines; l++) { this.lineCost[l] = this.lineCostOf(l); this.total += this.lineCost[l]!; }
      if (this.total < this.best) { this.best = this.total; this.bestAssign.set(this.cur); }
    }
  }

  lineRepair(line: number): boolean {
    const s = this.s;
    const idx = s.lineCells[line]!;
    const L = s.lineLens[line]!;
    for (let i = 0; i < L; i++) { lsCells[i] = this.cur[idx[i]!]!; this.patFixed[i] = s.grid[idx[i]!]!; }
    s.work += 2;
    linePattern(lsCells, this.patFixed, L, s.lineClues[line]!, this.patOut);
    const flips: number[] = [];
    for (let i = 0; i < L; i++) if (this.patOut[i] !== this.cur[idx[i]!]) flips.push(idx[i]!);
    if (!flips.length) return false;
    const before = this.total;
    for (const c of flips) this.applyFlip(c);
    const delta = this.total - before;
    if (delta <= 0) return true;
    if (s.rng() < Math.exp(-delta / this.temp)) return true;
    for (const c of flips) this.applyFlip(c);
    return false;
  }

  // Run until solved or workCap. Returns 'solved' | 'stuck'.
  run(workCap: number): string {
    const s = this.s;
    this.syncFixed();
    if (this.total === 0 && this.checkSolved()) return 'solved';
    while (s.work < workCap) {
      this.move++;
      s.work += 1;
      this.collectViol();
      if (!this.viol.length) { if (this.checkSolved()) return 'solved'; continue; }
      const line = this.viol[Math.floor(s.rng() * this.viol.length)]!;
      let moved = false;
      if (this.strong && this.sinceImprove > 150 && s.rng() < 0.4 && this.lineRepair(line)) {
        moved = true;
      } else if (s.rng() < 0.08) {
        const idx = s.lineCells[line]!;
        const L = s.lineLens[line]!;
        const cands: number[] = [];
        for (let i = 0; i < L; i++) if (s.grid[idx[i]!] === UNK) cands.push(idx[i]!);
        if (!cands.length) return 'stuck';
        this.applyFlip(cands[Math.floor(s.rng() * cands.length)]!);
        moved = true;
      } else {
        const bf = this.bestFlipIn([line], false) ?? this.bestFlipIn([line], true);
        if (!bf) return 'stuck';
        if (bf[1] > 0 && this.sinceImprove > 40 && this.tryPair(line)) {
          moved = true;
        } else if (this.strong && bf[1] > 0 && s.rng() < Math.exp(-bf[1] / this.temp)) {
          this.applyFlip(bf[0]);
          moved = true;
        } else {
          this.applyFlip(bf[0]);
          moved = true;
        }
      }
      if (!moved) return 'stuck';
      if (this.total === 0 && this.checkSolved()) return 'solved';
      if (this.strong) this.temp = Math.max(0.15, this.temp * 0.9995);
      if (this.total < this.best) {
        this.best = this.total;
        this.bestAssign.set(this.cur);
        this.sinceImprove = 0;
      } else if (++this.sinceImprove > 1500) {
        this.temp = 0.7;
        this.restarts++;
        if (this.restarts % 3 !== 0) this.perturb(2 + (this.restarts % 5));
        else this.resetFromBelief(0.03);
      }
      // Early hand-off: LS near a solution but polishing slowly -> let CDCL finish;
      // LS stalled far from a solution -> let CDCL try while LS resumes later.
      if ((this.best <= 4 && this.sinceImprove > 250) || (this.best <= 2 && this.sinceImprove > 120) || (this.best > 14 && this.sinceImprove > 900)) return 'early';
    }
    return 'stuck';
  }
}

// Resumable per-puzzle solver: step() advances one phase slice so the set-level
// scheduler can round-robin work across puzzles without repeating finished work.
class PuzzleSolver {
  p: Puzzle;
  s: Solver;
  cdcl: Cdcl | null = null;
  ls: LocalSearch | null = null;
  belief: Float64Array | null = null;
  phase = 0;
  phaseWork = 0;
  decRound = 0;
  dfsRestart = 0;
  rootCp = 0;
  done = false;
  solved = false;

  constructor(p: Puzzle) {
    this.p = p;
    this.s = new Solver(p);
    this.s.enqueueAll();
  }

  // Advance by roughly sliceWork work units. Returns true when finished (solved or failed).
  step(sliceWork: number): boolean {
    const s = this.s;
    const p = this.p;
    const area = p.w * p.h;
    const sliceEnd = s.work + sliceWork;
    while (!this.done) {
      if (this.phase === 0) {
        const r = s.propagate();
        if (r === 'contradiction') { this.done = true; break; }
        if (s.unkCount === 0) { this.solved = s.verify(); this.done = true; break; }
        this.phase = 1;
      } else if (this.phase === 1) {
        this.belief = bpBeliefs(s, s.work + area * 16, 400, 0.5, 0, 0);
        if (this.belief === null) { this.done = true; break; }
        // Cheap win: BP rounding already a solution?
        const probeGrid = new Int8Array(p.w * p.h);
        for (let c = 0; c < probeGrid.length; c++) probeGrid[c] = s.grid[c] !== UNK ? s.grid[c]! : this.belief[c]! >= 0 ? FIL : EMP;
        const saved = s.grid.slice();
        s.grid.set(probeGrid);
        const ok = s.verify();
        s.grid.set(saved);
        if (ok) { s.grid.set(probeGrid); this.solved = true; this.done = true; break; }
        this.cdcl = new Cdcl(s, this.belief);
        this.ls = new LocalSearch(s, this.belief);
        this.phase = 11;
        this.phaseWork = 0;
      } else if (this.phase === 11) {
        const budget = this.ls!.best <= 10 ? 700_000 : 400_000;
        const cap = Math.min(sliceEnd, s.work + Math.max(0, budget - this.phaseWork));
        const before = s.work;
        const status = this.ls!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { const savedGrid = s.grid.slice(); s.grid.set(this.ls!.cur); if (s.verify()) { s.unkCount = 0; this.solved = true; this.done = true; break; } s.grid.set(savedGrid); }
        if (status === 'early' || this.phaseWork >= budget) { this.cdcl!.reseedAssign(this.ls!.bestAssign); this.phase = 2; this.phaseWork = 0; }
        break;
      } else if (this.phase === 12) {
        const budget = this.ls!.best <= 12 ? 500_000 : 300_000;
        const cap = Math.min(sliceEnd, s.work + Math.max(0, budget - this.phaseWork));
        const before = s.work;
        const status = this.ls!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { const savedGrid = s.grid.slice(); s.grid.set(this.ls!.cur); if (s.verify()) { s.unkCount = 0; this.solved = true; this.done = true; break; } s.grid.set(savedGrid); }
        if (status === 'early' || this.phaseWork >= budget) { this.cdcl!.reseedAssign(this.ls!.bestAssign); this.phase = 7; this.phaseWork = 0; }
        break;
      } else if (this.phase === 2) {
        const cap = Math.min(sliceEnd, s.work + Math.max(0, 200_000 - this.phaseWork));
        const before = s.work;
        const status = this.cdcl!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        if (this.phaseWork >= 200_000) { this.cdcl!.cancelUntil(0); this.phase = 16; this.phaseWork = 0; }
        break;
      } else if (this.phase === 16) {
        if (this.phaseWork === 0) this.ls!.perturb(3);
        const budget = this.ls!.best <= 12 ? 500_000 : 300_000;
        const cap = Math.min(sliceEnd, s.work + Math.max(0, budget - this.phaseWork));
        const before = s.work;
        const status = this.ls!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { const savedGrid = s.grid.slice(); s.grid.set(this.ls!.cur); if (s.verify()) { s.unkCount = 0; this.solved = true; this.done = true; break; } s.grid.set(savedGrid); }
        if (status === 'early' || this.phaseWork >= budget) { this.cdcl!.reseedAssign(this.ls!.bestAssign); this.phase = 17; this.phaseWork = 0; }
        break;
      } else if (this.phase === 17) {
        const cap = Math.min(sliceEnd, s.work + Math.max(0, 200_000 - this.phaseWork));
        const before = s.work;
        const status = this.cdcl!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        if (this.phaseWork >= 200_000) { this.phase = 3; this.phaseWork = 0; }
        break;
      } else if (this.phase === 3) {
        // Reinforced BP variant.
        this.cdcl!.cancelUntil(0);
        const nb = bpBeliefs(s, s.work + area * 16, 400, 0.5, 0.03, 7);
        if (nb !== null) { this.belief = nb; this.cdcl!.reseed(nb); this.ls!.belief = nb; this.ls!.resetFromBelief(0); this.ls!.strong = true; this.ls!.temp = 0.7; }
        this.phase = 18;
        this.phaseWork = 0;
      } else if (this.phase === 18) {
        const budget = this.ls!.best <= 12 ? 500_000 : 300_000;
        const cap = Math.min(sliceEnd, s.work + Math.max(0, budget - this.phaseWork));
        const before = s.work;
        const status = this.ls!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { const savedGrid = s.grid.slice(); s.grid.set(this.ls!.cur); if (s.verify()) { s.unkCount = 0; this.solved = true; this.done = true; break; } s.grid.set(savedGrid); }
        if (status === 'early' || this.phaseWork >= budget) { this.cdcl!.reseedAssign(this.ls!.bestAssign); this.phase = 19; this.phaseWork = 0; }
        break;
      } else if (this.phase === 19) {
        const cap = Math.min(sliceEnd, s.work + Math.max(0, 200_000 - this.phaseWork));
        const before = s.work;
        const status = this.cdcl!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        if (this.phaseWork >= 200_000) { this.cdcl!.cancelUntil(0); this.cdcl!.reseedAssignOverwrite(this.ls!.bestAssign); this.phase = 20; this.phaseWork = 0; }
        break;
      } else if (this.phase === 20) {
        const cap = Math.min(sliceEnd, s.work + Math.max(0, 150_000 - this.phaseWork));
        const before = s.work;
        const status = this.cdcl!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        if (this.phaseWork >= 150_000) { this.phase = 4; this.phaseWork = 0; }
        break;
      } else if (this.phase === 4) {
        const cap = Math.min(sliceEnd, s.work + Math.max(0, 160_000 - this.phaseWork));
        const before = s.work;
        const status = this.cdcl!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        if (this.phaseWork >= 160_000) { this.phase = 5; this.phaseWork = 0; this.decRound = 0; }
        break;
      } else if (this.phase === 5) {
        // Decimation rounds.
        if (this.decRound >= 3) { this.phase = 6; this.phaseWork = 0; continue; }
        const cand: number[] = [];
        for (let c = 0; c < p.w * p.h; c++) if (s.grid[c] === UNK) cand.push(c);
        if (!cand.length) { this.phase = 6; continue; }
        cand.sort((a, b) => Math.abs(this.belief![b]!) - Math.abs(this.belief![a]!));
        const fixN = Math.min(cand.length, Math.max(20, Math.floor(cand.length * 0.08)));
        for (let i = 0; i < fixN; i++) {
          const c = cand[i]!;
          this.cdcl!.decide(c, this.belief![c]! >= 0 ? FIL : EMP);
        }
        let status = this.cdcl!.run(Math.min(sliceEnd, s.work + 60_000));
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        const nb = bpBeliefs(s, s.work + area * 12, 300, this.decRound === 1 ? 0.35 : 0.5, this.decRound === 2 ? 0.02 : 0, this.decRound === 2 ? 999 : 0);
        if (nb === null) { this.phase = 6; this.phaseWork = 0; break; }
        this.belief = nb;
        this.cdcl!.reseed(nb);
        status = this.cdcl!.run(Math.min(sliceEnd, s.work + 60_000));
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        this.decRound++;
        break;
      } else if (this.phase === 6) {
        // Noise-init BP variant.
        this.cdcl!.cancelUntil(0);
        const nb = bpBeliefs(s, s.work + area * 14, 350, 0.5, 0.02, 12345);
        if (nb !== null) { this.belief = nb; this.cdcl!.reseed(nb); if (this.ls) { this.ls.belief = nb; this.ls.resetFromBelief(0); this.ls.strong = true; this.ls.temp = 0.7; } else this.ls = new LocalSearch(s, nb); }
        this.phase = 12;
        this.phaseWork = 0;
      } else if (this.phase === 7) {
        const cap = Math.min(sliceEnd, s.work + Math.max(0, 160_000 - this.phaseWork));
        const before = s.work;
        const status = this.cdcl!.run(cap);
        this.phaseWork += s.work - before;
        if (status === 'solved') { this.solved = true; this.done = true; break; }
        if (status === 'unsat') { this.done = true; break; }
        if (this.phaseWork >= 160_000) { this.phase = 8; this.phaseWork = 0; }
        break;
      } else if (this.phase === 8) {
        // Probing + DFS fallback.
        this.cdcl!.cancelUntil(0);
        const r = probe(s, Math.min(sliceEnd, s.work + 60_000), 600, Infinity);
        if (r === 'solved') { this.solved = true; this.done = true; break; }
        this.rootCp = s.checkpoint();
        this.dfsRestart = 0;
        this.phase = 9;
      } else if (this.phase === 9) {
        if (this.dfsRestart >= LUBY.length) { this.phase = 10; continue; }
        s.undo(this.rootCp);
        const r = dfs(s, sliceEnd, LUBY[this.dfsRestart]! * 256, this.dfsRestart === 0 ? 1 : 0, this.dfsRestart > 0);
        this.dfsRestart++;
        if (r === 'solved') { this.solved = true; this.done = true; break; }
        if (r === 'contradiction') { this.phase = 10; continue; }
        break;
      } else {
        // Best effort fill by belief sign.
        if (this.belief) {
          for (let c = 0; c < p.w * p.h; c++) if (s.grid[c] === UNK) s.grid[c] = this.belief[c]! >= 0 ? FIL : EMP;
        }
        this.solved = s.verify();
        this.done = true;
        break;
      }
    }
    return this.done;
  }
}

function solvePuzzle(p: Puzzle, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const ps = new PuzzleSolver(p);
  while (!ps.step(80_000)) {
    if (ps.s.work >= budget) break;
  }
  if (!ps.done && ps.belief) {
    for (let c = 0; c < p.w * p.h; c++) if (ps.s.grid[c] === UNK) ps.s.grid[c] = ps.belief[c]! >= 0 ? FIL : EMP;
    ps.solved = ps.s.verify();
  }
  return { grid: ps.s.grid, solved: ps.solved, work: ps.s.work };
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
const GLOBAL_WORK = 1_300_000;
const solvers = new Map<string, PuzzleSolver>();
for (const id of ids) solvers.set(id, new PuzzleSolver(puzzles.get(id)!));
const order = ids.slice().sort((a, b) => {
  const pa = puzzles.get(a)!;
  const pb = puzzles.get(b)!;
  return pa.w * pa.h - pb.w * pb.h;
});
let totalWork = 0;
let active = order.slice();
let roundCap = 120_000;
while (active.length && totalWork < GLOBAL_WORK) {
  const next: string[] = [];
  let steppedPromising = false;
  for (let ai = 0; ai < active.length; ai++) {
    const id = active[ai]!;
    if (totalWork >= GLOBAL_WORK) { for (let aj = ai; aj < active.length; aj++) next.push(active[aj]!); break; }
    const ps = solvers.get(id)!;
    // Promise tier: LS close to a solution, or CDCL making real progress.
    const promising = !ps.ls || ps.ls.best <= 12 || ps.s.unkCount < 0.35 * ps.p.w * ps.p.h;
    if (ps.s.work >= roundCap) { next.push(id); continue; }
    if (promising) steppedPromising = true;
    const before = ps.s.work;
    const done = ps.step(promising ? 80_000 : 20_000);
    totalWork += ps.s.work - before;
    if (done) {
      writeFileSync(join(O, id, 'solution.txt'), gridText(ps.p, ps.s.grid));
      console.error(`${id} ${ps.p.w}x${ps.p.h} solved=${ps.solved} work=${Math.round(ps.s.work)}`);
    } else {
      next.push(id);
    }
  }
  active = next;
  if (!steppedPromising && active.length) roundCap *= 2;
}
for (const id of active) {
  const ps = solvers.get(id)!;
  if (ps.belief) {
    for (let c = 0; c < ps.p.w * ps.p.h; c++) if (ps.s.grid[c] === UNK) ps.s.grid[c] = ps.belief[c]! >= 0 ? FIL : EMP;
    ps.solved = ps.s.verify();
  }
  writeFileSync(join(O, id, 'solution.txt'), gridText(ps.p, ps.s.grid));
  console.error(`${id} ${ps.p.w}x${ps.p.h} solved=${ps.solved} work=${Math.round(ps.s.work)} (budget exhausted)`);
}
console.error(`total work=${Math.round(totalWork)}`);
