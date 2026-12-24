// The ink tank: how much ink a round allows, and where a line stops when it runs dry.
import { ink, smooth } from './core.ts'
import type { Pt, Stroke } from './core.ts'

export const TANKS = 5
const FLOOR = 15 // one straight stroke across 70% of the canvas: nothing cheaper can win

/** Tanks 1–5 shrink evenly from a typical person's ink to 10% above the machine's record. After that, one drop under your best. */
export function capacity(level: number, typical: number, record: number, best: number): number {
  const last = Math.min(record * 1.1, typical)
  const size = level < TANKS ? typical * (last / typical) ** (level / (TANKS - 1)) : Math.min(last, best - 1)
  return Math.max(FLOOR, Math.round(size * 10) / 10)
}

/** Add p to the live stroke. If that overdraws the tank, stop the line where the ink ends and return true. */
export function pour(live: Stroke, p: Pt, spent: number, cap: number): boolean {
  const from = live[live.length - 1]
  const cost = (q: Pt) => spent + ink([smooth([...live, q])])
  if (cost(p) <= cap) { live.push(p); return false }
  let lo = 0, hi = 1
  const at = (t: number): Pt => [from[0] + (p[0] - from[0]) * t, from[1] + (p[1] - from[1]) * t]
  for (let i = 0; i < 20; i++) { const mid = (lo + hi) / 2; if (cost(at(mid)) <= cap) lo = mid; else hi = mid }
  if (lo > 0) live.push(at(lo))
  return true
}
