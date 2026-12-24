import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { advance, clearTank, current, daily, dayOf, fail, newTurn, total } from '../src/turn.ts'
import { checkName, nameKey } from '../src/names.ts'
import type { Game } from '../src/turn.ts'
const g: Game = { objects: ['a', 'b', 'c', 'd', 'e'] }

test('points: tanks, leftover drops and one machine bonus', () => {
  const t = newTurn('A', g)
  assert.equal(clearTank(t, 30.4, 50, 22.8), 119)
  assert.equal(clearTank(t, 22.8, 42, 22.8), 119)   // a tie is not a win over the machine
  assert.equal(clearTank(t, 20, 35, 22.8), 215)
  assert.equal(clearTank(t, 20, 30, 22.8), 110)     // bonus only once
  assert.equal(t.over, false); clearTank(t, 20, 25, 22.8); assert.equal(t.over, true)
  assert.equal(total(t), 119 + 119 + 215 + 110 + 105); assert.equal(current(t).best, 20)
})
test('one refill per object, five objects per turn', () => {
  const t = newTurn('A', g)
  fail(t); assert.equal(t.over, false); fail(t); assert.equal(t.over, true)
  for (let i = 0; i < 4; i++) { assert.ok(advance(t, g)); assert.ok(t.refill && !t.over) }
  assert.equal(advance(t, g), false); assert.deepEqual(t.results.map(r => r.object), g.objects)
})
test('the daily game is the same for everyone and rotates', () => {
  const names = Array.from({ length: 24 }, (_, i) => 'n' + i), days = ['2027-01-01', '2027-01-02', '2027-01-03', '2027-01-04', '2027-01-05']
  for (const d of days) { assert.deepEqual(daily(d, names), daily(d, [...names])); assert.equal(new Set(daily(d, names)).size, 5) }
  assert.ok(new Set(days.flatMap(d => daily(d, names))).size > 14)
  assert.equal(dayOf(Date.parse('2027-01-02T04:59:00Z')), '2027-01-01'); assert.equal(dayOf(Date.parse('2027-01-02T05:01:00Z')), '2027-01-02')
})
test('no object comes back within a week', () => {
  const all = JSON.parse(readFileSync(new URL('../public/targets.json', import.meta.url), 'utf8')).map((t: { name: string }) => t.name), last = new Map<string, number>()
  for (let k = 0; k < 400; k++) for (const o of daily(new Date(Date.UTC(2026, 11, 25 + k)).toISOString().slice(0, 10), all)) {
    assert.ok(k - (last.get(o) ?? -99) >= 7, `${o} on day ${k}`); last.set(o, k)
  }
  assert.equal(last.size, all.length)
})
test('names: ordinary ones pass, abuse and lookalikes do not', () => {
  for (const n of ['Nicolas', 'José', 'Ana B', 'Scunthorpe', 'Cassandra', "O'Neil", 'DJ 2']) assert.ok('name' in checkName(n), n)
  for (const n of ['sh1t', 'f u c k', 'f.u.c.k', 'fück', 'fu ck', 'A', '12', 'x'.repeat(15), '<b>Bo</b>', 'Воb', '', null]) assert.ok('error' in checkName(n), String(n))
  assert.equal(nameKey('José B.'), nameKey('jose b'))
})
