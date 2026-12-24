// Party mode: one player's turn through a shared set of objects, and how it is scored.
import type { Stroke } from './core.ts'
import { TANKS } from './tank.ts'

export const OBJECTS = 5, PER_TANK = 100, MACHINE_BONUS = 100
export interface Result { object: string; tanks: number; points: number; best: number | null; beat: boolean; wins: Stroke[][] }
export interface Turn { name: string; day: string; results: Result[]; refill: boolean; over: boolean; offline?: boolean }
export interface Game { objects: string[] }

export const blank = (object: string): Result => ({ object, tanks: 0, points: 0, best: null, beat: false, wins: [] })
export const newTurn = (name: string, g: Game, day = ''): Turn => ({ name, day, results: [blank(g.objects[0])], refill: true, over: false })
export const total = (t: { results: Pick<Result, 'points'>[] }) => t.results.reduce((s, r) => s + r.points, 0)
export const current = (t: Turn) => t.results[t.results.length - 1]

/** 100 per tank, 1 per whole drop left over, and 100 once per object for beating the machine. Returns the points won. */
export function clearTank(t: Turn, drops: number, cap: number, record: number): number {
  const r = current(t), beat = !r.beat && Math.round(drops * 10) / 10 < record
  const won = PER_TANK + Math.max(0, Math.floor(cap - drops)) + (beat ? MACHINE_BONUS : 0)
  r.tanks++; r.points += won; r.best = Math.min(r.best ?? Infinity, drops); r.beat ||= beat
  t.over = r.tanks >= TANKS
  return won
}
/** Out of ink, or starting over. The spare refill saves you once per object. */
export function fail(t: Turn) { if (t.refill) t.refill = false; else t.over = true }
/** Move to the next object. False when the turn is finished. */
export function advance(t: Turn, g: Game): boolean {
  if (t.results.length >= g.objects.length) return false
  t.results.push(blank(g.objects[t.results.length])); t.refill = true; t.over = false
  return true
}
/** Calendar day in New York, where a new game starts at midnight. */
export const dayOf = (ms: number) => new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit' }).format(ms)
/** The day's five objects: the same for everyone. The list is split into two halves that take turns, and each is
 * reshuffled whenever it comes round, so with 60 objects none returns within a week. */
export function daily(day: string, names: string[]): string[] {
  const days = Math.floor(Math.floor(names.length / 2) / OBJECTS), n = Math.floor(Date.parse(day) / 864e5)
  const block = Math.floor(n / days), at = n % days, list = names.filter((_, i) => i % 2 === block % 2)
  let seed = block * 2654435761 >>> 0
  const random = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
  for (let i = list.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [list[i], list[j]] = [list[j], list[i]] }
  return list.slice(at * OBJECTS, (at + 1) * OBJECTS)
}
