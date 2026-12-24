// The scoreboard is gone for good: today's game must still be playable and scored. Usage: node test/offline.mjs URL OUT_DIR
import { chromium } from 'playwright-core'
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
const [url, out] = process.argv.slice(2), attack = JSON.parse(readFileSync(new URL('../../reports/attack-latest.json', import.meta.url)))
const b = await chromium.launch({ channel: 'chrome' }), page = await (await b.newContext({ viewport: { width: 390, height: 664 }, deviceScaleFactor: 2 })).newPage()
page.on('dialog', d => d.accept())
const visible = s => page.locator(s).isVisible(), text = s => page.textContent(s)
// The service answers normally first: the button must stay hidden.
await page.goto(url); await page.waitForFunction(() => !/Loading/.test(document.querySelector('#boardnote').textContent)); assert.equal(await visible('#offline'), false)
await page.route('**/api/**', r => r.fulfill({ status: 429, contentType: 'text/html', body: 'error code: 1027' }))
await page.reload(); await page.waitForSelector('#offline:not([hidden])'); await page.screenshot({ path: `${out}/offline.png` })
await page.fill('#name', 'Test'); await page.click('#join button'); await page.waitForFunction(() => document.querySelector('#joinerror').textContent); console.log(await text('#joinerror'))
await page.click('#offline')
for (const s of attack[(await text('#target')).replace(/^an? /, '')].trim.strokes) {
  const r = await page.locator('#pad').boundingBox(), at = ([x, y]) => [r.x + x * r.width, r.y + y * r.height]
  await page.mouse.move(...at(s[0])); await page.mouse.down(); for (const p of s.slice(1)) await page.mouse.move(...at(p), { steps: 2 }); await page.mouse.up()
}
await page.waitForFunction(() => document.querySelector('#board').classList.contains('won')); await page.click('#clear')
await page.reload(); assert.equal(await visible('#offline'), false); await page.click('#resume')
for (let i = 0; i < 5; i++) await page.click('#next')
await page.waitForSelector('details[data-name="You"]'); const total = +(await page.locator('details summary span').nth(2).textContent())
console.log(await text('#boardnote'), '| score', total); assert.ok(total > 100)
await page.reload(); await page.waitForSelector('details[data-name="You"]')   // still there later
await page.unroute('**/api/**'); await page.reload(); await page.waitForFunction(() => !/Loading/.test(document.querySelector('#boardnote').textContent))
assert.equal(await page.locator('details[data-name="You"]').count(), 0); assert.equal(await visible('#offline'), false)
console.log('offline ok'); await b.close()
