// Runs model.bin. Images and features are stored channel by channel (CHW).
interface LayerSpec { type: 'conv' | 'dw' | 'pw' | 'linear'; in: number; out: number; stride: number; scale: number; bias: number; weight: number }
export interface ModelSpec { version: string; temperature: number; categories: string[]; layers: LayerSpec[] }

export type Run = (img: Float32Array) => Float32Array

function unpack(spec: ModelSpec, bin: ArrayBuffer) {
  return spec.layers.map(l => {
    const per = l.type === 'dw' ? 9 : l.type === 'conv' ? 9 * l.in : l.in
    const scale = new Float32Array(bin.slice(l.scale, l.scale + 4 * l.out))
    const bias = new Float32Array(bin.slice(l.bias, l.bias + 4 * l.out))
    const q = new Int8Array(bin, l.weight, per * l.out)
    return { ...l, bias, w: Float32Array.from(q, (v, i) => v * scale[Math.floor(i / per)]) }
  })
}

/** Final layer, shared by both runners: average each channel, mix, softmax. */
function finish(l: Omit<LayerSpec, 'bias'> & { w: Float32Array; bias: Float32Array }, x: Float32Array, n: number, temperature: number): Float32Array {
  const mean = new Float32Array(l.in), a = n * n
  for (let c = 0; c < l.in; c++) { let s = 0; for (let i = 0; i < a; i++) s += x[c * a + i]; mean[c] = s / a }
  const out = new Float32Array(l.out)
  let max = -Infinity
  for (let o = 0; o < l.out; o++) {
    let s = l.bias[o]
    for (let c = 0; c < l.in; c++) s += l.w[o * l.in + c] * mean[c]
    out[o] = s / temperature; max = Math.max(max, out[o])
  }
  let sum = 0
  for (let o = 0; o < l.out; o++) sum += out[o] = Math.exp(out[o] - max)
  for (let o = 0; o < l.out; o++) out[o] /= sum
  return out
}

interface Kernel {
  memory: WebAssembly.Memory
  pointwise(x: number, w: number, bias: number, y: number, ins: number, outs: number, a: number): void
  filter3(x: number, w: number, bias: number, y: number, outs: number, n: number, stride: number, shared: number): void
}

/** Same model on the SIMD kernel. Throws where WebAssembly SIMD is missing; use loadModel there. */
export async function loadFast(spec: ModelSpec, bin: ArrayBuffer, wasm: BufferSource): Promise<Run> {
  const { instance } = await WebAssembly.instantiate(wasm, { env: { abort() { throw new Error('kernel') } } })
  const k = instance.exports as unknown as Kernel, layers = unpack(spec, bin)
  let end = 65536
  const room = (floats: number) => { const at = end; end += Math.ceil(floats / 4) * 16; return at }
  const input = room(64 * 64)
  let n = 64
  const placed = layers.map(l => { n /= l.stride; return { ...l, n, wAt: room(l.w.length), bAt: room(l.out), yAt: l.type === 'linear' ? 0 : room(l.out * n * n) } })
  k.memory.grow(Math.ceil(end / 65536))
  const f = new Float32Array(k.memory.buffer)
  for (const l of placed) { f.set(l.w, l.wAt / 4); f.set(l.bias, l.bAt / 4) }
  return img => {
    f.set(img, input / 4)
    let x = input, size = 64
    for (const l of placed) {
      if (l.type === 'linear') return finish(l, f.subarray(x / 4, x / 4 + l.in * size * size), size, spec.temperature)
      if (l.type === 'pw') k.pointwise(x, l.wAt, l.bAt, l.yAt, l.in, l.out, size * size)
      else k.filter3(x, l.wAt, l.bAt, l.yAt, l.out, size, l.stride, l.type === 'conv' ? 1 : 0)
      x = l.yAt; size = l.n
    }
    throw new Error('model has no output layer')
  }
}

/** Plain TypeScript runner: the readable reference, and the fallback for old browsers. */
export function loadModel(spec: ModelSpec, bin: ArrayBuffer): Run {
  const layers = unpack(spec, bin)
  return img => {
    let x = img, n = 64
    for (const l of layers) {
      if (l.type === 'linear') return finish(l, x, n, spec.temperature)
      const m = n / l.stride, y = new Float32Array(l.out * m * m)
      for (let o = 0; o < l.out; o++) {
        const at = o * m * m
        y.fill(l.bias[o], at, at + m * m)
        if (l.type === 'pw') {
          // Four input channels per pass: far fewer trips through memory. Channel counts are multiples of 16.
          const a = m * m, w = l.w, row = o * l.in
          for (let c = 0; c < l.in; c += 4) {
            const w0 = w[row + c], w1 = w[row + c + 1], w2 = w[row + c + 2], w3 = w[row + c + 3]
            const p0 = c * a, p1 = p0 + a, p2 = p1 + a, p3 = p2 + a
            for (let i = 0; i < a; i++) y[at + i] += w0 * x[p0 + i] + w1 * x[p1 + i] + w2 * x[p2 + i] + w3 * x[p3 + i]
          }
        } else {
          const ins = l.type === 'dw' ? 1 : l.in
          for (let c = 0; c < ins; c++) {
            const from = (l.type === 'dw' ? o : c) * n * n, wAt = (o * ins + c) * 9
            for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
              const w = l.w[wAt + ky * 3 + kx]
              for (let r = 0; r < m; r++) {
                const sr = r * l.stride + ky - 1
                if (sr < 0 || sr >= n) continue
                for (let q = 0; q < m; q++) {
                  const sc = q * l.stride + kx - 1
                  if (sc >= 0 && sc < n) y[at + r * m + q] += w * x[from + sr * n + sc]
                }
              }
            }
          }
        }
        for (let i = at; i < at + m * m; i++) if (y[i] < 0) y[i] = 0
      }
      x = y; n = m
    }
    throw new Error('model has no output layer')
  }
}
