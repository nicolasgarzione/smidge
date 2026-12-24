import { WIN, ink, smooth } from './core.ts'
import type { Pt, Stroke } from './core.ts'
import { TANKS, capacity, pour } from './tank.ts'
import { OBJECTS, advance, clearTank, current, daily, dayOf, fail, newTurn, total } from './turn.ts'
import type { Result, Turn } from './turn.ts'
import type { FromWorker, ToWorker } from './worker.ts'
import type { ModelSpec } from './net.ts'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const pad = $<HTMLCanvasElement>('pad'), board = $('board'), ctx = pad.getContext('2d')!
const base = import.meta.env.BASE_URL, API: string = import.meta.env.VITE_API ?? ''
const load = async (f: string) => { const r = await fetch(base + f, { cache: 'no-cache' }); if (!r.ok) throw new Error(f); return r }

let strokes: Stroke[] = [], live: Stroke | null = null, pointer = -1, won = false, dry = false, lost = false, cap = 0
let at = 0, tries = 1, frame = 0, lifted = 0

async function start() {
  const [spec, bin, targets] = await Promise.all([
    load('model.json').then(r => r.json() as Promise<ModelSpec>), load('model.bin').then(r => r.arrayBuffer()),
    load('targets.json').then(r => r.json() as Promise<{ name: string; typical: number; record: number }[]>)])
  const names = spec.categories
  const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  const send = (m: ToWorker) => worker.postMessage(m)
  send({ spec, bin })
  worker.onerror = () => { $('guess').textContent = 'The model stopped working. Reload to try again.' }
  const key = (k: string) => `smidge:${spec.version}:${k}`
  const get = (k: string) => { try { return localStorage.getItem(key(k)) } catch { return null } }
  const set = (k: string, v: string) => { try { localStorage.setItem(key(k), v) } catch { /* private mode */ } }
  const target = () => names.indexOf(targets[at].name)
  const smoothed = () => [...strokes, ...(live ? [live] : [])].map(smooth)
  // Party game, saved after every change so a reload doesn't lose a turn. turn = null means practice.
  const stored = <T>(k: string): T | null => { try { return JSON.parse(get(k) ?? 'null') } catch { return null } }
  const all = targets.map(t => t.name)
  let turn: Turn | null = null
  const save = () => set('turn', JSON.stringify(turn)), game = () => ({ objects: daily(turn!.day, all) })
  const best = () => turn ? current(turn).best ?? Infinity : Number(get('best:' + targets[at].name) ?? Infinity)
  const level = () => turn ? current(turn).tanks : Number(get('level:' + targets[at].name) ?? 0)
  const drawing = () => smoothed().map(s => s.map(q => q.map(n => +n.toFixed(4))))
  const log = (event: string, extra = {}) => {
    const all = JSON.parse(get('log') ?? '[]')
    all.push({ event, target: targets[at].name, tries, party: !!turn, tank: level() + 1, cap, time: Date.now(), ...extra })
    set('log', JSON.stringify(all.slice(-300)))
  }

  function paint() {
    const size = pad.width
    ctx.clearRect(0, 0, size, size)
    ctx.lineCap = ctx.lineJoin = 'round'; ctx.strokeStyle = '#1f2a5a'; ctx.lineWidth = size * 2 / 64
    for (const s of [...strokes, ...(live ? [live] : [])]) {
      ctx.beginPath(); ctx.moveTo(s[0][0] * size, s[0][1] * size)
      if (s.length === 1) ctx.lineTo(s[0][0] * size, s[0][1] * size + 0.01)
      for (const [x, y] of s.slice(1)) ctx.lineTo(x * size, y * size)
      ctx.stroke()
    }
  }

  // One guess at a time. While the worker is busy only the newest request waits, except that a finished
  // drawing is never replaced by a live preview. Requests from before a reset are ignored.
  type Ask = { strokes: Stroke[]; final: boolean }
  let id = 0, oldest = 0, asked: Ask | null = null, waiting: Ask | null = null
  function guess(final: boolean) {
    const s = smoothed()
    if (!s.length) return
    if (final || !waiting?.final) waiting = { strokes: s, final }
    pump()
  }
  function pump() {
    if (asked || !waiting) return
    asked = waiting; waiting = null
    send({ id: ++id, strokes: asked.strokes, target: target(), final: asked.final })
  }
  worker.onmessage = (e: MessageEvent<FromWorker>) => {
    const { v, done, ms, fast } = e.data, { strokes: s, final } = asked!
    if (done) asked = null
    if (e.data.id <= oldest || won) { pump(); return }
    if (final && !done) $('speed').textContent = `Lift to guess ${Math.round(performance.now() - lifted)} ms, one guess ${ms.toFixed(1)} ms${fast ? '' : ' (slow mode)'}`
    show(v, final && done, s)
    pump()
  }

  // The live bar uses one copy and stays under the mark. Only the five-copy check on release can pass it.
  function show(v: FromWorker['v'], final: boolean, s: Stroke[]) {
    const shown = v.win ? v.p : Math.min(v.p, WIN - 0.015)
    $('fill').style.transform = `scaleX(${shown})`
    const order = [...v.probs.keys()].sort((a, b) => v.probs[b] - v.probs[a]).slice(0, 3)
    $('guess').textContent = 'I see: ' + order.map(i => `${names[i]} ${Math.round(v.probs[i] * 100)}%`).join(', ')
    if (final && v.win) {
      strokes = s; live = null; pointer = -1; waiting = null  // the judged drawing is the one that counts
      won = true; gauge(); paint(); win(v.ink, v.p)
    } else if (final && dry && !waiting) lose(v)
  }

  function win(drops: number, p: number) {
    won = true; board.classList.add('won')
    const old = best(), tank = level(), better = drops < old
    if (better && !turn) set('best:' + targets[at].name, String(drops))
    log('win', { ink: drops, p, strokes: drawing() })
    let points = 0
    if (turn) {
      // Score the rounded drawing, because that's what the server will check.
      const kept = drawing() as Stroke[]
      points = clearTank(turn, ink(kept), cap, targets[at].record); current(turn).wins.push(kept)
    }
    if (turn) save(); else set('level:' + targets[at].name, String(tank + 1))
    const beat = Math.round(drops * 10) / 10 < targets[at].record, next = size()
    if (turn) $('guess').textContent = `Got it! +${points} points${beat ? ', and you beat the machine!' : '.'}`
    else $('guess').textContent = `Got it! ${drops.toFixed(1)} drops${beat ? ', and you beat the machine!' : tank === TANKS - 1 ? '. That was the last tank. Now beat yourself.' : `, ${(cap - drops).toFixed(1)} to spare.`}`
    $('clear').textContent = turn?.over ? onward() : `Next tank: ${next.toFixed(1)}`; $('clear').className = 'go'; showBest(); status()
  }
  function lose(v: FromWorker['v']) {
    const saw = names[v.top], sure = Math.floor(v.p * 100)
    lost = true; board.classList.add('lost'); log('dry', { saw, p: v.p, strokes: drawing() })
    $('guess').textContent = 'Out of ink! ' + (v.top !== target() ? `It saw ${saw}.`
      : `It was only ${sure}% sure.`)
    $('hint').textContent = ''; $('clear').className = 'go'
    if (turn) { fail(turn); save(); status() }
    $('clear').textContent = !turn ? 'Refill and retry' : turn.over ? onward() : 'Use spare refill'
  }
  const onward = () => turn!.results.length < OBJECTS ? 'Next object' : 'See scores'
  function status() {
    $('count').textContent = turn ? `${turn.name} · object ${turn.results.length} of ${OBJECTS} · ${total(turn)} points` : `Practice · object ${at + 1} of ${targets.length}`
    $('next').textContent = turn ? 'Skip object' : 'Next object'; $('next').hidden = !!turn?.over
  }
  function leaveObject() {
    if (advance(turn!, game())) { save(); open(all.indexOf(current(turn!).object)); return }
    const done = turn!
    if (done.offline) set('offline', JSON.stringify([{ name: done.name, day: done.day, total: total(done), results: done.results.map(({ wins, ...r }) => r) }, ...local()].slice(0, 50)))
    else set('unsent', JSON.stringify([...(stored<Turn[]>('unsent') ?? []), done]))
    turn = null; save(); home(done.name)
  }
  function play() { $('home').hidden = true; document.querySelector('main')!.hidden = false; scrollTo(0, 0) }
  type Row = { name: string; day: string; total: number; results: Omit<Result, 'wins'>[] }
  type Board = { day: string; objects: string[]; today: Row[]; best: Row[] }
  // Scores from games played while the scoreboard was unreachable. They stay on this device.
  const local = () => stored<Row[]>('offline') ?? []
  let scores: Board | null = null, down = false, tab: 'today' | 'best' = 'today', me = '', poll = 0
  // Names outlive model versions. The second key is where the first public version kept them.
  type Names = Record<string, { name: string; token: string }>
  const tokens = (): Names => { try { return JSON.parse(localStorage.getItem('smidge:names') ?? localStorage.getItem('smidge:strong1:names') ?? '{}') } catch { return {} } }
  class Refused extends Error {}
  async function api<T>(path: string, body?: unknown): Promise<T> {
    const r = await fetch(API + path, body ? { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(10000) } : { signal: AbortSignal.timeout(10000) })
    const data = await r.json()
    if (!r.ok) throw r.status < 500 && r.status !== 429 ? new Refused(data.error) : new Error(data.error)
    return data
  }
  // Finished turns wait here until the server has them, so a bad connection never loses a score.
  let sending = false
  async function sync() {
    if (sending) return
    sending = true
    let note = ''
    try {
      for (let queue = stored<Turn[]>('unsent') ?? []; queue.length; queue = stored<Turn[]>('unsent') ?? []) {
        const t = queue[0]
        try { await api('/api/score', { name: t.name, token: tokens()[t.name.toLowerCase()]?.token, day: t.day, model: spec.version, wins: t.results.map(r => r.wins) }) }
        catch (e) { if (!(e instanceof Refused)) throw e; note = `${t.name}’s score wasn’t accepted: ${e.message}` }
        set('unsent', JSON.stringify(queue.slice(1)))
      }
      scores = await api<Board>('/api/board'); down = false
    } catch {
      const mine = local().sort((a, b) => b.total - a.total), day = dayOf(Date.now()); down = true
      if (mine.length) scores = { day, objects: [], today: mine.filter(r => r.day === day), best: mine }
      note = (stored<Turn[]>('unsent') ?? []).length ? 'Can’t reach the scoreboard. Your score is saved and will be sent when it’s back.' : mine.length ? 'Can’t reach the scoreboard. These scores are from this device.' : 'Can’t reach the scoreboard right now.'
    }
    sending = false; $('offline').hidden = !down || !!stored<Turn>('turn'); drawBoard(note)
  }
  function drawBoard(note = '') {
    const rows = scores?.[tab] ?? [], cell = (tag: string, text: string) => Object.assign(document.createElement(tag), { textContent: text })
    const opened = new Set([...document.querySelectorAll<HTMLDetailsElement>('#board-list details[open]')].map(d => d.dataset.name))
    $('boardnote').textContent = note || (scores && !rows.length ? 'No scores yet. Be the first!' : '')
    $('today').setAttribute('aria-pressed', String(tab === 'today')); $('ever').setAttribute('aria-pressed', String(tab === 'best'))
    $('board-list').replaceChildren(...rows.map(t => {
      const box = document.createElement('details'), sum = document.createElement('summary'), table = document.createElement('table')
      sum.append(cell('span', `${1 + rows.filter(o => o.total > t.total).length}.`), cell('span', t.name), cell('span', String(t.total)))
      for (const r of t.results) {
        const row = table.insertRow(); row.append(cell('th', r.object))
        for (const v of [`${r.tanks} of ${TANKS} tanks`, r.best === null ? '–' : `${r.best.toFixed(1)} ink${r.beat ? ' ★' : ''}`, String(r.points)]) row.append(cell('td', v))
      }
      box.dataset.name = t.name; box.className = t.name === me ? 'me' : ''; box.open = opened.has(t.name); box.append(sum, table); return box
    }))
  }
  function home(player = '') {
    reset(); turn = null; me = player || me
    document.querySelector('main')!.hidden = true; $('home').hidden = false; $('joinerror').textContent = ''
    const paused = stored<Turn>('turn')
    $('offline').hidden = !down || !!paused; $('resume').hidden = !paused; $('join').hidden = !!paused
    if (paused) $('resume').textContent = `Continue ${paused.name}’s turn`
    if (player) { tab = 'today'; $('boardnote').textContent = `Sending ${player}’s score…` }
    void sync(); clearInterval(poll)
    poll = window.setInterval(() => { if (!$('home').hidden && !document.hidden) void sync() }, 30000)
    scrollTo(0, 0)
  }
  const size = () => capacity(level(), targets[at].typical, targets[at].record, best())
  function gauge() {
    const used = ink(smoothed()), left = dry && !won ? 0 : Math.max(0, cap - used)
    $('ink').textContent = used.toFixed(1); $('left').textContent = `${left.toFixed(1)} of ${cap.toFixed(1)} drops left`
    $('level').style.transform = `scaleX(${left / cap})`; $('level').className = left < cap / 4 ? 'low' : ''
  }
  function showBest() { $('best').textContent = best() < Infinity ? best().toFixed(1) : '–' }
  function reset() {
    strokes = []; live = null; pointer = -1; won = dry = lost = false; board.classList.remove('won', 'lost'); cap = size()
    $('tankname').textContent = level() < TANKS ? `Ink tank ${level() + 1} of ${TANKS}${turn ? turn.refill ? ' · 1 spare refill' : ' · no refills' : ''}` : 'Beat your best'
    $('clear').textContent = 'Start over'; $('clear').className = ''; paint(); gauge()
    oldest = id; waiting = null
    $('fill').style.transform = 'scaleX(0)'; $('guess').textContent = 'Start drawing.'; $('hint').textContent = ''
  }
  function open(i: number) {
    at = (i + targets.length) % targets.length; tries = 1
    const n = targets[at].name
    $('target').textContent = (/^The /.test(n) || /s$/.test(n) && !/(cactus|octopus|glass)$/.test(n) ? '' : /^([aeiou]|hour)/i.test(n) ? 'an ' : 'a ') + n
    status()
    $('record').textContent = targets[at].record.toFixed(1); showBest(); reset(); log('open')
  }

  const point = (e: PointerEvent): Pt => {
    const r = pad.getBoundingClientRect(), c = (v: number) => Math.min(1, Math.max(0, v))
    return [c((e.clientX - r.left) / r.width), c((e.clientY - r.top) / r.height)]
  }
  const extend = (p: Pt) => {
    const l = live![live!.length - 1]
    if ((p[0] !== l[0] || p[1] !== l[1]) && pour(live!, p, ink(strokes), cap)) { dry = true; finish() }
  }
  pad.addEventListener('pointerdown', e => {
    if (won || dry || pointer !== -1 || e.button !== 0) return
    e.preventDefault(); pointer = e.pointerId; pad.setPointerCapture(pointer); live = [point(e)]; soon()
  })
  pad.addEventListener('pointermove', e => {
    if (e.pointerId !== pointer || !live) return
    const events = e.getCoalescedEvents?.() ?? []
    for (const q of events.length ? events : [e]) if (live) extend(point(q))
    soon()
  })
  const lift = (e: PointerEvent) => {
    if (e.pointerId !== pointer || !live) return
    if (e.type === 'pointerup') extend(point(e))
    if (live) finish()
  }
  // A stroke ends when the finger lifts or the tank runs dry. Less than one drop can't start another stroke.
  function finish() {
    strokes.push(smooth(live!)); live = null; pointer = -1; if (cap - ink(strokes) < 1) dry = true; lifted = performance.now(); soon(); guess(true)
  }
  pad.addEventListener('pointerup', lift); pad.addEventListener('pointercancel', lift)
  // iPhones can still start a scroll, magnifier or double-tap zoom from a touch; the canvas wants none of them.
  for (const k of ['touchstart', 'touchmove', 'touchend'] as const) pad.addEventListener(k, e => e.preventDefault(), { passive: false })
  function soon() {
    frame ||= requestAnimationFrame(() => {
      frame = 0; paint(); gauge()
      if (live && !won) guess(false)
    })
  }
  $('clear').onclick = () => { if (strokes.length) { if (!won && !lost) log('clear', { ink: ink(smoothed()), strokes: drawing() }); tries++ }
    if (turn?.over) { leaveObject(); return }
    // In a turn, wiping a drawing costs the spare refill. Otherwise you could peek for free.
    if (turn && strokes.length && !won && !lost) {
      if (!turn.refill) { $('hint').textContent = 'No refills left. Finish this drawing or skip.'; return }
      fail(turn); save()
    }
    reset()
  }
  $('next').onclick = () => {
    if (!turn) open(at + 1)
    else if (confirm('Skip this object? You keep the points you have.')) leaveObject()
  }
  $('quit').onclick = () => { if (turn && strokes.length && !won && !lost) { fail(turn); save() } home() }
  $('offline').onclick = () => {
    const day = dayOf(Date.now())
    turn = { ...newTurn('You', { objects: daily(day, all) }, day), offline: true }; save(); play(); open(all.indexOf(current(turn).object))
  }
  $('practice').onclick = () => { turn = null; play(); open(at) }
  $('resume').onclick = () => {
    turn = stored<Turn>('turn'); if (!turn) return
    if (turn.over) { play(); leaveObject() } else { play(); open(all.indexOf(current(turn).object)) }
  }
  $('today').onclick = () => { tab = 'today'; drawBoard() }
  $('ever').onclick = () => { tab = 'best'; drawBoard() }
  $('join').onsubmit = async e => {
    e.preventDefault()
    const box = $<HTMLInputElement>('name'), wanted = box.value.replace(/\s+/g, ' ').trim(), button = $('join').querySelector('button')!
    const owned = tokens()
    button.disabled = true; $('joinerror').textContent = ''
    try {
      // A name belongs to the phone that first used it. Several friends can keep names on one phone.
      const who = await api<{ name: string; token: string }>('/api/join', { name: wanted, model: spec.version, token: owned[wanted.toLowerCase()]?.token })
      try { localStorage.setItem('smidge:names', JSON.stringify({ ...owned, [who.name.toLowerCase()]: who })) } catch { /* private mode */ }
      const day = dayOf(Date.now())
      box.value = ''; box.blur(); turn = newTurn(who.name, { objects: daily(day, all) }, day); save(); play(); open(all.indexOf(current(turn).object))
    } catch (err) { $('joinerror').textContent = err instanceof Refused ? err.message : 'Can’t reach the scoreboard. Try again, or play without it.'; if (!(err instanceof Refused)) { down = true; $('offline').hidden = false } }
    finally { button.disabled = false }
  }
  new ResizeObserver(() => { pad.width = pad.height = Math.round(pad.clientWidth * devicePixelRatio); paint() }).observe(pad)
  $('speed').hidden = location.hash !== '#debug'
  home()
}
start().catch(e => { $('guess').textContent = `Couldn’t load the game (${e.message}). Reload to try again.` })
