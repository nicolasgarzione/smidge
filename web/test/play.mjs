// Plays a real winning sketch in the page with a mouse. Usage: node test/play.mjs URL OUT_DIR
import { chromium } from 'playwright-core'
import { readFileSync } from 'node:fs'
const [url, out] = process.argv.slice(2)
const targets = JSON.parse(readFileSync(new URL('../public/targets.json', import.meta.url)))
const attack = JSON.parse(readFileSync(new URL('../../reports/attack-latest.json', import.meta.url)))
const b = await chromium.launch({ channel: 'chrome' })
const page = await b.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
const errors = []
page.on('pageerror', e => errors.push(e.message)); page.on('console', m => m.type() === 'error' && errors.push(m.text()))
await page.goto(url); await page.click('#practice')
const text = id => page.textContent('#' + id)
const draw = async strokes => {
  const r = await page.locator('#pad').boundingBox()
  for (const s of strokes) {
    const at = ([x, y]) => [r.x + Math.min(x, .999) * r.width, r.y + Math.min(y, .999) * r.height]
    await page.mouse.move(...at(s[0])); await page.mouse.down()
    for (const p of s.slice(1)) await page.mouse.move(...at(p), { steps: 6 })
    await page.mouse.up()
  }
}
await page.screenshot({ path: `${out}/start.png` })
let wins = 0
for (const t of targets.slice(0, 6)) {
  await draw(attack[t.name].trim.strokes)
  await page.waitForFunction(() => document.querySelector('#board').classList.contains('won'), null, { timeout: 3000 }).catch(() => {})
  const won = await page.evaluate(() => document.querySelector('#board').classList.contains('won'))
  console.log(t.name, won, 'ink', await text('ink'), '|', await text('guess')); wins += won
  if (won && wins === 1) await page.screenshot({ path: `${out}/won.png` })
  await page.click('#clear')
  if (await text('ink') !== '0.0' || !(await text('tankname')).includes('2 of 5')) errors.push(t.name + ': next tank did not open')
  await page.click('#next')
}
// Climb every tank with one drawing, then check that it no longer fits, and that a refill works.
for (let i = 0; !(await text('target')).includes('ice cream') && i < targets.length; i++) await page.click('#next')
const caps = []
const has = c => page.waitForFunction(c => document.querySelector('#board').classList.contains(c), c, { timeout: 3000 })
for (let i = 1; i < 5; i++) { caps.push(await text('left')); await draw(attack['ice cream'].trim.strokes); await has('won'); await page.click('#clear') }
console.log(caps.join(' > '), '>', await text('left'), '|', await text('tankname'))
await draw(attack['ice cream'].trim.strokes); await has('lost')
console.log(await text('guess'), 'used', await text('ink'), '|', await text('left'))
await page.screenshot({ path: `${out}/lost.png` })
await page.click('#clear'); if (await text('ink') !== '0.0') errors.push('refill failed')
const wide = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
console.log({ wins, of: 6, sidewaysScroll: wide, errors })
await b.close(); process.exit(errors.length || wide ? 1 : 0)
