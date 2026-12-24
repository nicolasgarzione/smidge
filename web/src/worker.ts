// Runs the model off the main thread, so a slow guess can never delay the player's finger.
import { judge } from './core.ts'
import type { Stroke, Verdict } from './core.ts'
import { loadFast, loadModel } from './net.ts'
import type { ModelSpec, Run } from './net.ts'
import kernelUrl from './kernel.wasm?url'

export type ToWorker = { spec: ModelSpec; bin: ArrayBuffer } | { id: number; strokes: Stroke[]; target: number; final: boolean }
/** ms = time for one guess. A finished drawing gets a quick first answer, then the five-copy verdict (done). */
export interface FromWorker { id: number; done: boolean; v: Verdict; ms: number; fast: boolean }

let ready: Promise<{ run: Run; fast: boolean }>
async function open(spec: ModelSpec, bin: ArrayBuffer) {
  try {
    const run = await loadFast(spec, bin, await (await fetch(kernelUrl)).arrayBuffer())
    run(new Float32Array(4096))
    return { run, fast: true }
  } catch { return { run: loadModel(spec, bin), fast: false } }
}
self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const m = e.data
  if ('spec' in m) { ready = open(m.spec, m.bin); return }
  const { run, fast } = await ready, t = performance.now()
  const v = judge(m.strokes, m.target, run, 1), ms = performance.now() - t
  self.postMessage({ id: m.id, done: !m.final, v, ms, fast } satisfies FromWorker)
  if (m.final) self.postMessage({ id: m.id, done: true, v: judge(m.strokes, m.target, run, 5), ms, fast } satisfies FromWorker)
}
