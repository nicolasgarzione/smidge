// Draws a snowman with quick real-time touch input on a slowed CPU. Usage: node test/touch.mjs URL [slowdown]
// Use the http LAN address: like the phone, it has no getCoalescedEvents (secure pages only).
import { chromium } from 'playwright-core'
const [url, slow = '8'] = process.argv.slice(2)
const b = await chromium.launch({ channel: 'chrome' })
const page = await (await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true })).newPage()
const errors = []; page.on('pageerror', e => errors.push(e.message))
await page.addInitScript(() => {
  window.seen = { down: 0, move: 0, up: 0, cancel: 0, longest: 0 }
  for (const k of ['down', 'move', 'up', 'cancel']) addEventListener('pointer' + k, () => window.seen[k]++, true)
  new PerformanceObserver(l => l.getEntries().forEach(e => { window.seen.longest = Math.max(window.seen.longest, Math.round(e.duration)) })).observe({ entryTypes: ['longtask'] })
})
await page.goto(url); await page.click('#practice')
for (let i = 0; i < 3; i++) await page.click('#next')  // butterfly: circles won't win early
await page.waitForTimeout(500)
await page.evaluate(() => { window.seen.longest = 0 })
const cdp = await page.context().newCDPSession(page), r = await page.locator('#pad').boundingBox()
await cdp.send('Emulation.setCPUThrottlingRate', { rate: +slow })
const sleep = ms => new Promise(f => setTimeout(f, ms)), sent = []
const touch = (type, x, y) => sent.push(cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x: r.x + x * r.width, y: r.y + y * r.height }] }))
let expected = 0
for (const [cy, rad] of [[.2, .1], [.44, .14], [.76, .18]]) {
  const at = i => [.5 + rad * Math.cos(i * Math.PI / 20), cy + rad * Math.sin(i * Math.PI / 20)]
  touch('touchStart', ...at(0))
  for (let i = 1; i <= 40; i++) { await sleep(10); touch('touchMove', ...at(i)) }
  touch('touchEnd'); expected += 1 + 40 * Math.PI * rad; await sleep(120)
}
await Promise.all(sent); await page.waitForTimeout(1500)
const got = +(await page.textContent('#ink')), won = await page.evaluate(() => document.querySelector('#board').classList.contains('won'))
console.log({ slowdown: +slow, expectedInk: +expected.toFixed(1), gotInk: got, won, ...(await page.evaluate(() => window.seen)), coalesced: await page.evaluate(() => 'getCoalescedEvents' in PointerEvent.prototype), errors })
console.log(await page.textContent('#speed'))
await page.screenshot({ path: '../reports/shots/touch.png' })
await b.close(); process.exit(errors.length || Math.abs(got / expected - 1) > .06 ? 1 : 0)
