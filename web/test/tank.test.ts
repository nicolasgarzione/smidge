import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { ink, smooth } from '../src/core.ts'
import type { Stroke } from '../src/core.ts'
import { TANKS, capacity, pour } from '../src/tank.ts'

test('tanks shrink, and the machine record always fits in the first five', () => {
  for (const t of JSON.parse(readFileSync(new URL('../public/targets.json', import.meta.url)).toString())) {
    const c = Array.from({ length: TANKS }, (_, i) => capacity(i, t.typical, t.record, Infinity))
    c.forEach((v, i) => { assert.ok(v >= t.record, t.name); if (i) assert.ok(v < c[i - 1], t.name) })
    assert.equal(capacity(TANKS, t.typical, t.record, 20), Math.min(c[TANKS - 1], 19))
  }
})
test('a line never spends more ink than the tank holds', () => {
  for (const wobble of [0, 0.004, 0.1]) {
    const live: Stroke = [[0.05, 0.5]]
    let dry = false
    for (let i = 1; i < 400 && !dry; i++) dry = pour(live, [0.05 + (i % 90) / 100, 0.5 + wobble * Math.sin(i)], 7, 25)
    const used = 7 + ink([smooth(live)])
    assert.ok(dry); assert.ok(used <= 25 + 1e-6 && used > 24.9, String(used))
  }
})
