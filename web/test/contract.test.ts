import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fit, ink, judge, raster, smooth, span } from '../src/core.ts'
import type { Stroke } from '../src/core.ts'
import { loadFast, loadModel } from '../src/net.ts'

const read = (p: string) => readFileSync(new URL(p, import.meta.url))
const fixtures = JSON.parse(read('../../shared/fixtures.json').toString())
const bin = read('../public/model.bin')
const run = loadModel(JSON.parse(read('../public/model.json').toString()), new Uint8Array(bin).buffer)

test('Python and TypeScript agree on every shared drawing', () => {
  let worstPixel = 0, worstP = 0
  fixtures.forEach((f: any, n: number) => {
    const s = (f.strokes as Stroke[]).map(smooth)
    assert.deepEqual(s.map(q => q.length), f.counts, `smoothing, drawing ${n}`)
    assert.ok(Math.abs(ink(s) - f.ink) < 0.01, `ink, drawing ${n}`)
    assert.ok(Math.abs(span(s) - f.span) < 1e-6, `frame, drawing ${n}`)
    raster(fit(s)).forEach((v, i) => { worstPixel = Math.max(worstPixel, Math.abs(v - f.pixels[i])) })
    const v = judge(s, f.top, run)
    worstP = Math.max(worstP, Math.abs(v.p - f.p))
    assert.equal(v.top, f.top, `top answer, drawing ${n}`)
    assert.equal(v.win, f.win, `win, drawing ${n}`)
  })
  console.log({ drawings: fixtures.length, worstPixel, worstP })
  assert.ok(worstPixel <= 0.01); assert.ok(worstP <= 0.01)
})

test('size makes no difference to the guess, and smaller is cheaper', () => {
  const at = (d: Stroke[], k: number) => d.map(s => s.map(([x, y]): [number, number] => [.5 + (x - .5) * k, .5 + (y - .5) * k]))
  for (const f of fixtures.slice(6)) {
    const big = at((f.strokes as Stroke[]).map(smooth), 0.7 / f.span), small = at(big, 0.4)
    const a = judge(big, f.top, run), b = judge(small, f.top, run)
    assert.ok(Math.abs(a.p - b.p) < 1e-3); assert.ok(ink(small) < ink(big))
  }
})
test('the SIMD runner gives the same answers', async () => {
  const fast = await loadFast(JSON.parse(read('../public/model.json').toString()), new Uint8Array(bin).buffer, read('../src/kernel.wasm'))
  let worst = 0
  for (const f of fixtures) {
    const s = (f.strokes as Stroke[]).map(smooth), a = judge(s, f.top, run), b = judge(s, f.top, fast)
    assert.equal(b.top, f.top); assert.equal(b.win, f.win)
    a.probs.forEach((p, i) => { worst = Math.max(worst, Math.abs(p - b.probs[i])) })
  }
  const img = raster(fixtures[20].strokes), t = performance.now()
  for (let i = 0; i < 200; i++) fast(img)
  console.log({ worstVsPlain: worst, simdMs: (performance.now() - t) / 200 })
  assert.ok(worst < 1e-3)
})

test('one guess is fast', () => {
  const img = raster(fixtures[20].strokes)
  for (let i = 0; i < 50; i++) run(img)
  const t = performance.now()
  for (let i = 0; i < 100; i++) run(img)
  const ms = (performance.now() - t) / 100
  console.log({ msPerGuess: ms })
  assert.ok(ms < 30)
})
