// AssemblyScript, compiled to src/kernel.wasm by `npm run kernel`. All arguments are byte addresses.

/** Mix channels. Pixel count a must be a multiple of 16; sixteen pixels stay in registers at a time. */
export function pointwise(x: usize, w: usize, bias: usize, y: usize, ins: i32, outs: i32, a: i32): void {
  const step = <usize>a << 2, zero = f32x4.splat(0)
  for (let o = 0; o < outs; o++) {
    const row = w + ((<usize>o * ins) << 2), b = v128.load32_splat(bias + (<usize>o << 2))
    for (let i: usize = 0; i < step; i += 64) {
      let s0 = b, s1 = b, s2 = b, s3 = b, p = x + i
      for (let c = 0; c < ins; c++) {
        const k = v128.load32_splat(row + (<usize>c << 2))
        s0 = f32x4.add(s0, f32x4.mul(k, v128.load(p)))
        s1 = f32x4.add(s1, f32x4.mul(k, v128.load(p, 16)))
        s2 = f32x4.add(s2, f32x4.mul(k, v128.load(p, 32)))
        s3 = f32x4.add(s3, f32x4.mul(k, v128.load(p, 48)))
        p += step
      }
      const q = y + <usize>o * step + i
      v128.store(q, f32x4.max(s0, zero)); v128.store(q, f32x4.max(s1, zero), 16)
      v128.store(q, f32x4.max(s2, zero), 32); v128.store(q, f32x4.max(s3, zero), 48)
    }
  }
}

/** One 3 x 3 filter per output channel, padding 1. Input is one shared channel (shared = 1) or its own. */
export function filter3(x: usize, w: usize, bias: usize, y: usize, outs: i32, n: i32, stride: i32, shared: i32): void {
  const m = n / stride
  for (let o = 0; o < outs; o++) {
    const from = x + (shared ? 0 : (<usize>(o * n * n)) << 2), k = w + ((<usize>o * 9) << 2), b = load<f32>(bias + (<usize>o << 2))
    let q = y + ((<usize>(o * m * m)) << 2)
    for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) {
      let s = b
      const sr = r * stride - 1, sc = c * stride - 1
      for (let ky = 0; ky < 3; ky++) {
        const yy = sr + ky
        if (yy < 0 || yy >= n) continue
        for (let kx = 0; kx < 3; kx++) {
          const xx = sc + kx
          if (xx >= 0 && xx < n) s += load<f32>(k + (<usize>(ky * 3 + kx) << 2)) * load<f32>(from + (<usize>(yy * n + xx) << 2))
        }
      }
      store<f32>(q, max<f32>(s, 0)); q += 4
    }
  }
}
