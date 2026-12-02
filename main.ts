// Nonogram solver for make.fun nonogram-solver-01.
// Method: exact line solving by DP over block placements, queue propagation with a trail (undo stack),
// full probing (each unknown cell tried both ways; contradictions rule values out, agreements are kept),
// then depth-first search branching on whole-line placements when a line has few left, otherwise on the
// most impactful cell of the most constrained line. All budgets count line solves, never the clock, so
// two executions write the same bytes.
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
const cnt = new Float64Array((MAXK + 1) * (MAXL + 1));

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

function countPlacements(cells: Int8Array, L: number, clue: number[], cap: number): number {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    const c = cells[i]!;
    ePre[i + 1] = ePre[i]! + (c === EMP ? 1 : 0);
    fPre[i + 1] = fPre[i]! + (c === FIL ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = fPre[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const pbase = (j - 1) * W1;
    cnt[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = cells[i - 1] !== FIL ? cnt[base + i - 1]! : 0;
      const s = i - len;
      if (s >= 0 && ePre[i]! - ePre[s]! === 0) {
        if (j === 1) v += cnt[s]!;
        else if (s >= 1 && cells[s - 1] !== FIL) v += cnt[pbase + s - 1]!;
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * W1 + L]!;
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

class Solver {
  p: Puzzle;
  grid: Int8Array;
  trail: number[] = [];
  queue: number[] = [];
  inQueue: Uint8Array;
  work = 0;
  lineCells: Int32Array[] = [];
  lineClues: number[][] = [];
  lineLens: number[] = [];
  cellRow: Int32Array;
  cellCol: Int32Array;
  scratchIn = new Int8Array(MAXL);
  scratchOut = new Int8Array(MAXL);
  nLines: number;

  constructor(p: Puzzle) {
    this.p = p;
    const { w, h } = p;
    this.grid = new Int8Array(w * h);
    this.nLines = h + w;
    this.inQueue = new Uint8Array(this.nLines);
    this.cellRow = new Int32Array(w * h);
    this.cellCol = new Int32Array(w * h);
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
    }
    for (let x = 0; x < w; x++) {
      const idx = new Int32Array(h);
      for (let y = 0; y < h; y++) idx[y] = y * w + x;
      this.lineCells.push(idx);
      this.lineClues.push(p.cols[x]!);
      this.lineLens.push(h);
    }
  }

  enqueue(line: number): void {
    if (!this.inQueue[line]) { this.inQueue[line] = 1; this.queue.push(line); }
  }
  enqueueAll(): void { for (let i = 0; i < this.nLines; i++) this.enqueue(i); }
  setCell(cell: number, v: number): boolean {
    const cur = this.grid[cell]!;
    if (cur === v) return true;
    if (cur !== UNK) return false;
    this.grid[cell] = v;
    this.trail.push(cell);
    this.enqueue(this.cellRow[cell]!);
    this.enqueue(this.cellCol[cell]!);
    return true;
  }
  checkpoint(): number { return this.trail.length; }
  undo(cp: number): void {
    while (this.trail.length > cp) { const cell = this.trail.pop()!; this.grid[cell] = UNK; }
    this.queue.length = 0;
    this.inQueue.fill(0);
  }
  unknowns(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNK) n++;
    return n;
  }
  propagate(): string {
    const q = this.queue;
    let head = 0;
    while (head < q.length) {
      const line = q[head++]!;
      this.inQueue[line] = 0;
      const idx = this.lineCells[line]!;
      const L = this.lineLens[line]!;
      let unk = 0;
      for (let i = 0; i < L; i++) {
        const v = this.grid[idx[i]!]!;
        this.scratchIn[i] = v;
        if (v === UNK) unk++;
      }
      if (unk === 0) {
        if (!this.lineFits(this.scratchIn, L, this.lineClues[line]!)) return 'contradiction';
        continue;
      }
      this.work++;
      if (!solveLine(this.scratchIn, L, this.lineClues[line]!, this.scratchOut)) return 'contradiction';
      for (let i = 0; i < L; i++) {
        const want = this.scratchOut[i]!;
        if (want !== UNK && this.scratchIn[i] === UNK) {
          if (!this.setCell(idx[i]!, want)) return 'contradiction';
        }
      }
    }
    q.length = 0;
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
  lineUnknownCounts(): Int32Array {
    const counts = new Int32Array(this.nLines);
    for (let l = 0; l < this.nLines; l++) {
      const idx = this.lineCells[l]!;
      let n = 0;
      for (let i = 0; i < idx.length; i++) if (this.grid[idx[i]!] === UNK) n++;
      counts[l] = n;
    }
    return counts;
  }
  lineCellsInto(line: number): Int8Array {
    const idx = this.lineCells[line]!;
    const L = this.lineLens[line]!;
    for (let i = 0; i < L; i++) this.scratchIn[i] = this.grid[idx[i]!]!;
    return this.scratchIn;
  }
}

function trial(s: Solver, cell: number, value: number): { status: string; start: number } {
  const start = s.checkpoint();
  if (!s.setCell(cell, value)) return { status: 'contradiction', start };
  const r = s.propagate();
  if (r === 'contradiction') return { status: 'contradiction', start };
  return { status: s.unknowns() === 0 ? 'solved' : 'stuck', start };
}

function probe(s: Solver, budget: number): string {
  let r = s.propagate();
  if (r === 'contradiction') return 'contradiction';
  if (s.unknowns() === 0) return s.verify() ? 'solved' : 'contradiction';
  for (let round = 0; round < 1000; round++) {
    if (s.work > budget) return 'stuck';
    const counts = s.lineUnknownCounts();
    const cells: number[] = [];
    for (let i = 0; i < s.grid.length; i++) if (s.grid[i] === UNK) cells.push(i);
    cells.sort((a, b) => {
      const ka = Math.min(counts[s.cellRow[a]!]!, counts[s.cellCol[a]!]!);
      const kb = Math.min(counts[s.cellRow[b]!]!, counts[s.cellCol[b]!]!);
      return ka - kb || a - b;
    });
    let moved = false;
    for (const cell of cells) {
      if (s.grid[cell] !== UNK) continue;
      if (s.work > budget) return 'stuck';
      const cp = s.checkpoint();
      const a = trial(s, cell, FIL);
      if (a.status === 'solved') return 'solved';
      const aChanges: number[] = [];
      const aVals: number[] = [];
      if (a.status !== 'contradiction') {
        for (let t = a.start; t < s.trail.length; t++) { aChanges.push(s.trail[t]!); aVals.push(s.grid[s.trail[t]!]!); }
      }
      s.undo(cp);
      const b = trial(s, cell, EMP);
      if (b.status === 'solved') return 'solved';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      const bChanges: number[] = [];
      const bVals: number[] = [];
      if (b.status !== 'contradiction') {
        for (let t = b.start; t < s.trail.length; t++) { bChanges.push(s.trail[t]!); bVals.push(s.grid[s.trail[t]!]!); }
      }
      s.undo(cp);
      const toSet = new Map<number, number>();
      if (a.status === 'contradiction') toSet.set(cell, EMP);
      else if (b.status === 'contradiction') toSet.set(cell, FIL);
      else {
        const bMap = new Map<number, number>();
        for (let i = 0; i < bChanges.length; i++) bMap.set(bChanges[i]!, bVals[i]!);
        for (let i = 0; i < aChanges.length; i++) {
          const c = aChanges[i]!;
          if (c === cell) continue;
          if (bMap.get(c) === aVals[i]) toSet.set(c, aVals[i]!);
        }
      }
      if (toSet.size > 0) {
        for (const [c, v] of toSet) if (!s.setCell(c, v)) return 'contradiction';
        r = s.propagate();
        if (r === 'contradiction') return 'contradiction';
        if (s.unknowns() === 0) return s.verify() ? 'solved' : 'contradiction';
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

function chooseBranch(s: Solver, budget: number): Frame | null {
  const counts = s.lineUnknownCounts();
  const lines: number[] = [];
  for (let l = 0; l < s.nLines; l++) if (counts[l]! > 0) lines.push(l);
  lines.sort((a, b) => counts[a]! - counts[b]! || a - b);
  for (let li = 0; li < Math.min(lines.length, 12); li++) {
    const line = lines[li]!;
    if (counts[line]! > 40) break;
    const cells = s.lineCellsInto(line);
    const L = s.lineLens[line]!;
    s.work++;
    const n = countPlacements(cells, L, s.lineClues[line]!, 64);
    if (n >= 1 && n <= 24) {
      const placements = enumeratePlacements(cells, L, s.lineClues[line]!, 24);
      if (placements.length >= 1) {
        return { cp: 0, kind: 'line', cell: -1, values: placements.map((_, i) => i), placements, line, next: 0 };
      }
    }
  }
  const candSet = new Set<number>();
  for (let li = 0; li < Math.min(lines.length, 6); li++) {
    const idx = s.lineCells[lines[li]!]!;
    for (let i = 0; i < idx.length; i++) if (s.grid[idx[i]!] === UNK) candSet.add(idx[i]!);
    if (candSet.size >= 24) break;
  }
  let bestCell = -1;
  let bestScore = -1;
  let bestOrder: number[] = [FIL, EMP];
  for (const cell of candSet) {
    if (s.work > budget) break;
    const cp = s.checkpoint();
    const a = trial(s, cell, FIL);
    const aDet = a.status === 'contradiction' ? -1 : s.trail.length - a.start;
    s.undo(cp);
    const b = trial(s, cell, EMP);
    const bDet = b.status === 'contradiction' ? -1 : s.trail.length - b.start;
    s.undo(cp);
    if (aDet === -1 && bDet === -1) continue;
    if (aDet === -1) return { cp: 0, kind: 'cell', cell, values: [EMP], placements: null, line: -1, next: 0 };
    if (bDet === -1) return { cp: 0, kind: 'cell', cell, values: [FIL], placements: null, line: -1, next: 0 };
    const score = Math.min(aDet, bDet) * 1000 + Math.max(aDet, bDet);
    if (score > bestScore) { bestScore = score; bestCell = cell; bestOrder = aDet >= bDet ? [FIL, EMP] : [EMP, FIL]; }
  }
  if (bestCell < 0) {
    const line = lines[0]!;
    const idx = s.lineCells[line]!;
    for (let i = 0; i < idx.length; i++) if (s.grid[idx[i]!] === UNK) { bestCell = idx[i]!; break; }
  }
  return { cp: 0, kind: 'cell', cell: bestCell, values: bestOrder, placements: null, line: -1, next: 0 };
}

function search(s: Solver, budget: number, probeDepth: number): string {
  const stack: Frame[] = [];
  const enterNode = (depth: number): string => {
    if (s.unknowns() === 0) return s.verify() ? 'solved' : 'contradiction';
    if (depth <= probeDepth) {
      const r = probe(s, budget);
      if (r !== 'stuck') return r;
    }
    return 'stuck';
  };
  let r = s.propagate();
  if (r === 'contradiction') return 'contradiction';
  r = enterNode(0);
  if (r !== 'stuck') return r;
  const rootFrame = chooseBranch(s, budget);
  if (!rootFrame) return 'stuck';
  rootFrame.cp = s.checkpoint();
  stack.push(rootFrame);
  while (stack.length > 0) {
    if (s.work > budget) return 'stuck';
    const fr = stack[stack.length - 1]!;
    if (fr.next >= fr.values.length) { s.undo(fr.cp); stack.pop(); continue; }
    s.undo(fr.cp);
    const v = fr.values[fr.next++]!;
    let ok = true;
    if (fr.kind === 'cell') ok = s.setCell(fr.cell, v);
    else ok = applyPlacement(s, fr.line, fr.placements![v]!);
    if (!ok) continue;
    if (s.propagate() === 'contradiction') continue;
    r = enterNode(stack.length);
    if (r === 'solved') return 'solved';
    if (r === 'contradiction') continue;
    const child = chooseBranch(s, budget);
    if (!child) continue;
    child.cp = s.checkpoint();
    stack.push(child);
  }
  return 'stuck';
}

function solvePuzzle(p: Puzzle, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const s = new Solver(p);
  s.enqueueAll();
  let r = probe(s, Math.floor(budget * 0.45));
  if (r === 'solved') return { grid: s.grid, solved: true, work: s.work };
  if (r === 'contradiction') return { grid: s.grid, solved: false, work: s.work };
  r = search(s, budget, 1);
  if (r === 'solved') return { grid: s.grid, solved: true, work: s.work };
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
  if (area <= 900) return 300_000;
  if (area <= 2600) return 1_200_000;
  return 3_000_000;
}
const unsolved: string[] = [];
for (const id of ids) {
  const p = puzzles.get(id)!;
  const { grid, solved, work } = solvePuzzle(p, budgetFor(p));
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  console.error(`${id} ${p.w}x${p.h} solved=${solved} work=${work}`);
  if (!solved) unsolved.push(id);
}
for (const id of unsolved) {
  const p = puzzles.get(id)!;
  const s = new Solver(p);
  s.enqueueAll();
  let r = probe(s, 2_000_000);
  if (r !== 'solved' && r !== 'contradiction') r = search(s, 8_000_000, 2);
  if (r === 'solved') writeFileSync(join(O, id, 'solution.txt'), gridText(p, s.grid));
  console.error(`${id} phase2 solved=${r === 'solved'} work=${s.work}`);
}
