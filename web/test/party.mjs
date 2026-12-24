// Two friends on separate phones play today's game against the running scores service, then we try to cheat it. Usage: node test/party.mjs URL OUT_DIR [SCORES_URL]
import { chromium } from 'playwright-core'
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
const [url, out, api = url] = process.argv.slice(2), attack = JSON.parse(readFileSync(new URL('../../reports/attack-latest.json', import.meta.url)))
// Fake players once appeared on the real scoreboard and alarmed people. Local only.
for (const u of [url, api]) if (!/^(localhost|127\.|192\.168\.)/.test(new URL(u).hostname)) { console.error('Refusing to add test players to a live scoreboard.'); process.exit(1) }
const b = await chromium.launch({ channel: 'chrome' }), errors = [], tag = Math.random().toString(36).slice(2, 6)
const phone = async () => {
  const p = await (await b.newContext({ viewport: { width: 390, height: 664 }, deviceScaleFactor: 2 })).newPage()
  p.on('pageerror', e => errors.push(e.message)); p.on('dialog', d => d.accept())
  await p.goto(url); await p.waitForSelector('#join'); return p
}
const [ana, bo] = [await phone(), await phone()], A = 'Ana ' + tag, B = 'Bo ' + tag
let page = ana
const text = s => page.textContent(s)
const has = c => page.waitForFunction(c => document.querySelector('#board').classList.contains(c), c, { timeout: 4000 })
const draw = async strokes => {
  const r = await page.locator('#pad').boundingBox(), at = ([x, y]) => [r.x + Math.min(x, .999) * r.width, r.y + Math.min(y, .999) * r.height]
  for (const s of strokes) { await page.mouse.move(...at(s[0])); await page.mouse.down(); for (const p of s.slice(1)) await page.mouse.move(...at(p), { steps: 2 }); await page.mouse.up() }
}
const best = async () => draw(attack[(await text('#target')).replace(/^an? /, '')].trim.strokes)
const scrawl = () => draw([Array.from({ length: 40 }, (_, i) => [i % 2 ? .95 : .05, .02 + i / 42])])
const seen = {}
async function turn(name, tanks) {
  await page.fill('#name', name); await page.click('#join button'); await page.waitForSelector('main:not([hidden])'); seen[name] = []
  for (let o = 0; o < 5; o++) {
    seen[name].push(await text('#target'))
    for (let k = 0; k < tanks[o]; k++) { await best(); await has('won'); if (k < 4) await page.click('#clear') }
    if (tanks[o] < 5) {
      await scrawl(); await has('lost'); assert.equal(await text('#clear'), 'Use spare refill'); await page.click('#clear')
      if (name === A && o === 1) { await page.reload(); await page.click('#resume') }  // reload mid-turn
      assert.match(await text('#tankname'), /no refills/)
      await scrawl(); await has('lost')
    }
    if (name === A && !o) await page.screenshot({ path: `${out}/turn.png` })
    assert.equal(await text('#clear'), o < 4 ? 'Next object' : 'See scores'); await page.click('#clear')
  }
}
const problem = async name => { await page.fill('#name', name); await page.click('#join button'); await page.waitForFunction(() => document.querySelector('#joinerror').textContent); return text('#joinerror') }
await turn(A, [5, 1, 0, 2, 1])
await page.waitForSelector(`details[data-name="${A}"]`)
page = bo
console.log('taken:', await problem(A), '| rude:', await problem('f u c k')); assert.match(await problem(A), /taken/); assert.match(await problem('sh1t'), /different/)
// Bo finishes while the scoreboard is unreachable; the score must arrive later.
await page.route('**/api/score', r => r.abort()); await turn(B, [1, 1, 0, 0, 0])
await page.waitForFunction(() => /saved and will be sent/.test(document.querySelector('#boardnote').textContent))
await page.unroute('**/api/score'); await page.reload(); await page.waitForSelector(`details[data-name="${B}"]`)
assert.deepEqual(seen[A], seen[B])
const read = () => page.$$eval('details', d => d.map(x => ({ head: [...x.querySelectorAll('summary span')].map(s => s.textContent), rows: [...x.querySelectorAll('tr')].map(r => [...r.children].map(c => c.textContent)) })))
let rows = (await read()).filter(r => [A, B].includes(r.head[1]))
for (const r of rows) { console.log(r.head.join(' '), r.rows.map(x => x.join(' / '))); assert.equal(r.rows.reduce((s, x) => s + +x[3], 0), +r.head[2]) }
assert.deepEqual(rows.map(r => r.head[1]), [A, B]); assert.deepEqual(rows[0].rows.map(r => r[1][0]), ['5', '1', '0', '2', '1'])
page = ana; await page.waitForSelector(`details[data-name="${B}"]`, { timeout: 20000 }); console.log('Bo appeared on Ana’s phone without a reload')
await page.click('#ever'); assert.ok((await read()).some(r => r.head[1] === B)); await page.click('#today')
await page.locator('details summary').first().click(); await page.screenshot({ path: `${out}/scores.png`, fullPage: true })
// Cheating straight at the service.
const mine = await page.evaluate(() => { const k = Object.keys(localStorage).find(k => k.endsWith(':names')); return { ...Object.values(JSON.parse(localStorage[k]))[0], } })
mine.model = (await (await fetch(new URL('model.json', url))).json()).version
const post = async (path, body) => { const r = await fetch(new URL(path, api), { method: 'POST', body: JSON.stringify(body) }); return [r.status, (await r.json()).error] }
const { day } = await (await fetch(new URL('/api/board', api))).json(), none = [[], [], [], [], []], line = [[[0, .5], [.8, .5]]], ok = { ...mine, day, wins: none }
const big = [Array.from({ length: 200 }, (_, i) => [i % 2, i / 200])]
for (const [what, body, want] of [['wrong token', { ...ok, token: 'x' }, 403], ['old day', { ...ok, day: '2026-01-01' }, 410], ['too much ink', { ...ok, wins: [[big], [], [], [], []] }, 400],
 ['six tanks', { ...ok, wins: [Array(6).fill(line), [], [], [], []] }, 400], ['made-up total', { ...ok, total: 99999 }, 200], ['junk', { ...ok, wins: 'lots' }, 400], ['not json', undefined, 400]]) {
  const [status, error] = await post('/api/score', body); console.log(what, status, error ?? ''); assert.equal(status, want, what)
}
const after = (await (await fetch(new URL('/api/board', api))).json()).today.find(r => r.name === A); assert.equal(after.total, +rows[0].head[2])
assert.deepEqual(errors, []); console.log('party ok'); await b.close()
