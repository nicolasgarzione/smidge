// Shared rules in TypeScript. Must match shared/CONTRACT.md and train/core.py.
export type Pt = [number, number]
export type Stroke = Pt[]
export const SIZE = 64, EPS = 2 / 255, WIN = 0.8
/** The model sees every drawing zoomed to this size. */
export const FIT = 0.9
export const SHIFTS: Pt[] = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]

function segDist(p: Pt, a: Pt, b: Pt): number {
  const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy
  const t = l2 === 0 ? 0 : Math.min(1, Math.max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)
}

export function smooth(s: Stroke): Stroke {
  if (s.length < 3) return s.slice()
  const keep = new Uint8Array(s.length)
  keep[0] = keep[s.length - 1] = 1
  const stack: [number, number][] = [[0, s.length - 1]]
  while (stack.length) {
    const [a, b] = stack.pop()!
    let best = EPS, at = -1
    for (let i = a + 1; i < b; i++) {
      const d = segDist(s[i], s[a], s[b])
      if (d > best) { best = d; at = i }
    }
    if (at >= 0) { keep[at] = 1; stack.push([a, at], [at, b]) }
  }
  return s.filter((_, i) => keep[i])
}

export function ink(strokes: Stroke[]): number {
  let total = 0
  for (const s of strokes) {
    total += 1
    for (let i = 1; i < s.length; i++) total += 20 * Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1])
  }
  return total
}

export function span(strokes: Stroke[]): number {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity
  for (const s of strokes) for (const [x, y] of s) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y)
  }
  return x1 < x0 ? 0 : Math.max(x1 - x0, y1 - y0)
}

/** Centre the drawing and zoom it so its longer side is FIT. Size on the canvas then can't matter. */
export function fit(strokes: Stroke[]): Stroke[] {
  const xs = strokes.flatMap(s => s.map(p => p[0])), ys = strokes.flatMap(s => s.map(p => p[1])), side = span(strokes)
  const k = side > 0 ? FIT / side : 1, mid = (v: number[]) => (v.reduce((a, b) => Math.min(a, b)) + v.reduce((a, b) => Math.max(a, b))) / 2
  const cx = mid(xs), cy = mid(ys)
  return strokes.map(s => s.map(([x, y]): Pt => [(x - cx) * k + 0.5, (y - cy) * k + 0.5]))
}

function drawSeg(img: Float32Array, ax: number, ay: number, bx: number, by: number) {
  const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - 2)), x1 = Math.min(SIZE - 1, Math.ceil(Math.max(ax, bx) + 2))
  const y0 = Math.max(0, Math.floor(Math.min(ay, by) - 2)), y1 = Math.min(SIZE - 1, Math.ceil(Math.max(ay, by) + 2))
  const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy
  for (let r = y0; r <= y1; r++) for (let c = x0; c <= x1; c++) {
    const ex = c + 0.5 - ax, ey = r + 0.5 - ay
    const t = l2 === 0 ? 0 : Math.min(1, Math.max(0, (ex * dx + ey * dy) / l2))
    const v = Math.min(1, 1.5 - Math.sqrt((ex - t * dx) ** 2 + (ey - t * dy) ** 2))
    if (v > img[r * SIZE + c]) img[r * SIZE + c] = v
  }
}

export function raster(strokes: Stroke[], shift: Pt = [0, 0]): Float32Array {
  const img = new Float32Array(SIZE * SIZE), [sx, sy] = shift
  for (const s of strokes) {
    if (s.length === 1) drawSeg(img, s[0][0] * SIZE + sx, s[0][1] * SIZE + sy, s[0][0] * SIZE + sx, s[0][1] * SIZE + sy)
    for (let i = 1; i < s.length; i++)
      drawSeg(img, s[i - 1][0] * SIZE + sx, s[i - 1][1] * SIZE + sy, s[i][0] * SIZE + sx, s[i][1] * SIZE + sy)
  }
  return img
}

export interface Verdict { probs: Float32Array; top: number; p: number; ink: number; win: boolean }

/** Judge smoothed strokes against a target. shifts = 1 for the live bar, 5 for the real check. */
export function judge(strokes: Stroke[], target: number, run: (img: Float32Array) => Float32Array, shifts = 5): Verdict {
  const zoomed = fit(strokes)
  let probs = new Float32Array(0)
  for (let k = 0; k < shifts; k++) {
    const p = run(raster(zoomed, SHIFTS[k]))
    if (!k) probs = new Float32Array(p.length)
    for (let i = 0; i < p.length; i++) probs[i] += p[i] / shifts
  }
  let top = 0
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[top]) top = i
  return { probs, top, p: probs[target], ink: ink(strokes),
    win: shifts === 5 && top === target && probs[target] >= WIN }
}
