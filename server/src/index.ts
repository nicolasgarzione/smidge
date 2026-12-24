// Shared scoreboard. Players send drawings, not scores: the points are worked out here with the game's own code.
// The model itself is not run here, so a made-up drawing could still pass; drawings are kept so scores can be checked.
import targets from '../../web/public/targets.json'
import model from '../../web/public/model.json'
import { checkName, nameKey } from '../../web/src/names.ts'
import { ink } from '../../web/src/core.ts'
import type { Stroke } from '../../web/src/core.ts'
import { TANKS, capacity } from '../../web/src/tank.ts'
import { advance, clearTank, daily, dayOf, newTurn, total } from '../../web/src/turn.ts'
import type { Turn } from '../../web/src/turn.ts'

interface Env { DB: D1Database; LIMIT: RateLimit }
const ORIGINS = ['https://nicolasgarzione.github.io']
const names = targets.map(t => t.name)
class Refuse extends Error { constructor(public status: number, message: string) { super(message) } }

const hash = async (s: string) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)))].map(b => b.toString(16).padStart(2, '0')).join('')

function isDrawing(d: unknown): d is Stroke[] {
  return Array.isArray(d) && d.length > 0 && d.length <= 80 && d.every(s => Array.isArray(s) && s.length > 0 && s.length <= 500 &&
    s.every(p => Array.isArray(p) && p.length === 2 && p.every(n => typeof n === 'number' && n >= 0 && n <= 1)))
}

/** Replay a turn from its winning drawings: five objects, each a list of one drawing per tank cleared. */
export function score(name: string, day: string, wins: unknown): Turn {
  const game = { objects: daily(day, names) }, turn = newTurn(name, game)
  if (!Array.isArray(wins) || wins.length !== game.objects.length) throw new Refuse(400, 'Incomplete turn.')
  wins.forEach((drawings: unknown, i) => {
    if (i) advance(turn, game)
    const t = targets.find(t => t.name === game.objects[i])!
    if (!Array.isArray(drawings) || drawings.length > TANKS) throw new Refuse(400, 'Too many tanks.')
    drawings.forEach((d: unknown, tank) => {
      const cap = capacity(tank, t.typical, t.record, Infinity)
      if (!isDrawing(d) || ink(d) > cap + 0.05) throw new Refuse(400, 'That drawing breaks the rules.')
      clearTank(turn, ink(d), cap, t.record)
    })
  })
  return turn
}

/** Refuse pages left open from before a release: at joining, so nobody plays a whole turn that can't count. */
function current(body: any) {
  if (body?.model !== model.version) throw new Refuse(410, 'The game was updated. Reload to play the new version.')
}

async function join(body: any, env: Env) {
  current(body)
  const checked = checkName(body?.name)
  if ('error' in checked) throw new Refuse(400, checked.error)
  const key = nameKey(checked.name)
  // Coming back: a browser that already owns the name proves it here, before playing rather than after.
  if (typeof body.token === 'string') {
    const mine = await env.DB.prepare('SELECT name FROM players WHERE key = ? AND token = ?').bind(key, await hash(body.token)).first<{ name: string }>()
    if (mine) return { name: mine.name, token: body.token }
  }
  const token = crypto.randomUUID()
  const made = await env.DB.prepare('INSERT INTO players (key, name, token, created) VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING')
    .bind(key, checked.name, await hash(token), Date.now()).run()
  if (!made.meta.changes) throw new Refuse(409, 'That name is taken on another phone or browser. Add an initial?')
  return { name: checked.name, token }
}

async function submit(body: any, env: Env) {
  const key = nameKey(String(body?.name ?? ''))
  const player = await env.DB.prepare('SELECT name, token FROM players WHERE key = ?').bind(key).first<{ name: string; token: string }>()
  if (!player || player.token !== await hash(String(body?.token ?? ''))) throw new Refuse(403, 'This phone doesn’t own that name.')
  current(body)
  // Yesterday still counts, for turns that run past midnight.
  if (![dayOf(Date.now()), dayOf(Date.now() - 864e5)].includes(body.day)) throw new Refuse(410, 'That day’s game is over.')
  const turn = score(player.name, body.day, body.wins), results = turn.results.map(({ wins, ...r }) => r)
  const points = total(turn), shown = JSON.stringify(results), now = Date.now()
  await env.DB.batch([
    env.DB.prepare(`INSERT INTO turns (key, day, model, total, results, drawings, created) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
      ON CONFLICT DO UPDATE SET total = ?4, results = ?5, drawings = ?6, created = ?7 WHERE ?4 > total`)
      .bind(key, body.day, model.version, points, shown, JSON.stringify(body.wins), now),
    env.DB.prepare(`INSERT INTO bests (model, key, day, total, results, created) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
      ON CONFLICT DO UPDATE SET day = ?3, total = ?4, results = ?5, created = ?6 WHERE ?4 > total`)
      .bind(model.version, key, body.day, points, shown, now)])
  return { total: points }
}

async function board(env: Env) {
  const day = dayOf(Date.now()), from = (table: string) => `SELECT p.name, t.day, t.total, t.results FROM ${table} t JOIN players p ON p.key = t.key WHERE t.model = ?`
  const [today, best] = await env.DB.batch<{ name: string; day: string; total: number; results: string }>([
    env.DB.prepare(`${from('turns')} AND t.day = ? ORDER BY t.total DESC, t.created LIMIT 50`).bind(model.version, day),
    env.DB.prepare(`${from('bests')} ORDER BY t.total DESC, t.created LIMIT 50`).bind(model.version)])
  const open = (r: typeof today) => r.results.map(x => ({ ...x, results: JSON.parse(x.results) }))
  return { day, objects: daily(day, names), today: open(today), best: open(best) }
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const origin = req.headers.get('origin') ?? '', path = new URL(req.url).pathname
    const headers: Record<string, string> = { 'cache-control': 'no-store', vary: 'origin' }
    if (ORIGINS.includes(origin)) Object.assign(headers, { 'access-control-allow-origin': origin, 'access-control-allow-headers': 'content-type', 'access-control-max-age': '86400' })
    if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers })
    try {
      if (req.method === 'GET' && path === '/api/board') return Response.json(await board(env), { headers })
      if (req.method !== 'POST' || !['/api/join', '/api/score'].includes(path)) throw new Refuse(404, 'Not found.')
      if (!(await env.LIMIT.limit({ key: req.headers.get('cf-connecting-ip') ?? 'local' })).success) throw new Refuse(429, 'Too fast. Try again in a minute.')
      const text = await req.text()
      if (text.length > 300_000) throw new Refuse(413, 'Too big.')
      let body: unknown
      try { body = JSON.parse(text) } catch { throw new Refuse(400, 'Bad request.') }
      return Response.json(await (path === '/api/join' ? join(body, env) : submit(body, env)), { headers })
    } catch (e) {
      if (e instanceof Refuse) return Response.json({ error: e.message }, { status: e.status, headers })
      console.error(e); return Response.json({ error: 'The scoreboard had a problem.' }, { status: 500, headers })
    }
  },
}
