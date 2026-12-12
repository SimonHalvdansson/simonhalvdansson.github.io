import { GLOW, BRICK, GLASS, WOOD, SLATE, HALF, tint, both } from './model.js'
import { TAU } from './kit.js'
import { ridge } from './architecture.js'
export const plaster = [
  0xffcf68, 0xee935c, 0xcf633e, 0xf6c889, 0xd86d4a, 0xfcb13c, 0xffde9c, 0xc76849, 0xf4a468
]
const slate = [0x3f4958, 0x453c45, 0x2c4555, 0x496465, 0x396054, 0x754d4a]
export function mansard(p, w, d, h, cap = 0x3e4954, r = 1.052, dormers = true, night = false) {
  const x = w / 2 + 0.18,
    z = d / 2 + 0.19
  const width = Math.min(x * 0.85, 0.768 * r),
    depth = Math.min(z * 0.77, 0.853 * r)
  const a = x - width,
    b = z - depth,
    m = h + 0.83 * r
  for (const i of both) {
    p.quad(cap, [-i * x, h, i * z], [i * x, h, i * z], [i * a, m, i * b], [-i * a, m, i * b], SLATE)
    p.quad(cap, [i * x, h, i * z], [i * x, h, -i * z], [i * a, m, -i * b], [i * a, m, i * b], SLATE)
    p.quad(
      cap,
      [-i * a, m, i * b],
      [i * a, m, i * b],
      [i * a * 0.682, h + 1.573 * r, 0],
      [-i * a * 0.682, h + 1.573 * r, 0],
      SLATE
    )
    p.tri(cap, [i * a, m, i * b], [i * a, m, -i * b], [i * a * 0.682, h + 1.573 * r, 0], SLATE)
    if (dormers) {
      const g = p.at(0, h, 0, i > 0 ? 0 : Math.PI),
        n = Math.floor(w / 2.48)
      for (let j = 0; j < n; j++) {
        const t = g.at(((j + 0.5 - n * 0.5) * w) / n, 0.056, z - 0.47)
        t.block(cap, 0, 0.451, 0, 1.007, 0.902, 0.835)
        t.block(0xe6d6bf, 0, 0.423, 0.422, 0.754, 0.738, 0.057)
        t.pane(night ? 0xffb850 : 0x314862, 0, 0.437, 0.463, 0.58, 0.612, night ? GLOW : GLASS)
        t.pane(0xead5ba, 0, 0.432, 0.481, 0.061, 0.628)
        t.block(0x37404e, 0, 0.944, -0.061, 1.164, 0.148, 1.074)
      }
    }
  }
  p.block(cap, 0, h + 1.594 * r, 0, 1.39 * a, 0.094, 0.145)
}
export function awning(b, x, y, z, w, c = 0xf14234, d = 1.041) {
  const n = Math.ceil(w / 0.292)
  for (let j = 0; j < n; j++) {
    const k = j % 2 ? 0xffedc1 : c
    const t = b.at(x - w * 0.5 + ((j + 0.5) * w) / n, y, z)
    t.quad(
      k,
      [(-w / n) * 0.5, 0, 0],
      [(w / n) * 0.5, 0, 0],
      [(w / n) * 0.5, -0.49, d],
      [(-w / n) * 0.5, -0.49, d]
    )
    t.block(k, 0, -0.611, d, w / n, 0.242, 0.057)
  }
  for (const i of both)
    b.beam(0x2c4345, [x + i * w * 0.464, y - 0.91, z], [x + i * w * 0.464, y - 0.513, z + d], 0.036)
}
export function windowBay(t, x, y, z, w, h, lit, detail = 1, frame = 0xffefd8, cap = false) {
  const glass = lit ? 0xffbd5e : t.pick([0x193147, 0x365570, 0x263b58, 0x496683, 0x132a43, 0x284d5c])
  if (detail) {
    t.pane(tint(frame, 0.484), x, y - 0.061, z + 0.024, w + 0.189, h + 0.231)
    t.pane(frame, x, y, z + 0.041, w + 0.133, h + 0.119)
  }
  const f = z + 0.06
  t.pane(glass, x, y, f, w, h, lit ? GLOW : GLASS)
  if (!detail) return
  t.pane(frame, x, y, f + 0.03, 0.054, h + 0.034)
  t.pane(frame, x, y + 0.134 * h, f + 0.034, w, 0.046)
  if (detail > 1) {
    t.block(frame, x, y - h * 0.5 - 0.061, f + 0.03, w + 0.251, 0.077, 0.229)
    if (cap) {
      t.block(frame, x, y + h * 0.5 + 0.141, f + 0.078, w + 0.265, 0.099, 0.246)
      t.tri(
        frame,
        [x - w * 0.63, y + h * 0.5 + 0.186, f + 0.162],
        [x + w * 0.63, y + h * 0.5 + 0.186, f + 0.162],
        [x, y + h * 0.5 + 0.384, f + 0.162]
      )
    }
  }
}
// Swedish street fronts with stucco bands, dormers, rolled metal roofs,
// chimney pots and fine shopfronts. Six façade variants per block.
export function tenement(p, w, d, levels, opt = {}) {
  const {
    night = false,
    c = p.pick(plaster),
    cap = p.pick(slate),
    detail = 1,
    shop = false,
    hStep = 1.717,
    stone = false
  } = opt
  const cream = 0xffe5b3,
    frame = p.pick([0xe9ebdc, 0xfff4e6, 0xffdfb6, 0xfae8be, 0xd7e6cf])
  const trim = tint(c, 0.764),
    style = Math.floor(p.r() * 6),
    plinth = shop ? 2.57 : 1.05,
    h = plinth + hStep * levels + 0.259
  p.block(c, 0, h / 2, 0, w, h, d, stone ? BRICK : 0)
  p.block(trim, 0, plinth * 0.5, 0, w + 0.081, plinth, d + 0.086)
  p.block(cream, 0, plinth, 0, w + 0.171, 0.138, d + 0.164)
  p.block(trim, 0, h - 0.21, 0, w + 0.254, 0.186, d + 0.257)
  p.block(cream, 0, h - 0.07, 0, w + 0.36, 0.159, d + 0.355)
  p.block(cap, 0, h + 0.018, 0, w + 0.41, 0.112, d + 0.415)
  if (style === 2 || style === 5) ridge(p, w, d, h + 0.09, 1.41, cap, c)
  else mansard(p, w, d, h + 0.039, cap, 1.31, detail > 0, night)
  for (let k = 0; k < (detail ? 3 : 1); k++) {
    const x = (p.r() - 0.5) * (w - 1.521),
      z = (p.r() - 0.5) * d * 0.518
    const q = p.at(x, h + 1.1, z)
    q.block(cap, 0, 0.383, 0, 0.566, 1.881, 0.56)
    q.block(tint(cap, 0.76), 0, 1.371, 0, 0.74, 0.126, 0.695)
    if (detail) for (const s of both) q.tower(0x463a40, s * 0.14, 1.604, 0, 0.092, 0.096, 0.343, 6)
  }
  if (detail)
    for (const s of both)
      for (const k of both) {
        p.block(cream, s * (w / 2 - 0.087), h / 2, k * (d / 2 + 0.012), 0.23, h - 0.229, 0.148)
        p.block(cap, s * (w / 2 - 0.197), h * 0.498, k * (d / 2 + 0.096), 0.052, h - 0.185, 0.071)
      }
  for (let j = 0; j < 4; j++) {
    const t = p.at(0, 0, 0, j * HALF),
      span = j % 2 ? d : w,
      z = (j % 2 ? w : d) / 2
    const cols = Math.max(2, Math.floor((span - 0.54) / (detail === 2 ? 1.371 : 1.684))),
      step = (span - 0.532) / cols
    if (style === 4 && detail) t.block(cream, 0, h - hStep - 0.233, z, span + 0.081, 0.151, 0.206)
    for (let k = 0; k < levels; k++) {
      for (let i = 0; i < cols; i++) {
        const x = (i + 0.5 - cols / 2) * step,
          y = plinth + (k + 0.52) * hStep
        const dt = j === 0 ? detail : Math.max(0, detail - 1)
        windowBay(
          t,
          x,
          y,
          z,
          Math.min(step * 0.535, 0.899),
          hStep * (style === 3 ? 0.683 : 0.612),
          p.r() < (night ? 0.65 : 0.043),
          dt,
          frame,
          style === 0 || (k === 1 && style === 3)
        )
        if (detail > 1 && k % 2 && j === 0 && (i === 0 || i === cols - 1) && style % 2 === 0) {
          const m = t.at(x, y - 0.59, z)
          m.block(frame, 0, 0, 0.312, 1.46, 0.115, 0.691)
          m.block(0x293339, 0, 0.692, 0.625, 1.441, 0.049, 0.077)
          for (let q = -4; q <= 4; q++) m.block(0x303839, q * 0.164, 0.351, 0.625, 0.029, 0.691, 0.038)
          m.block(0x853623, 0, 0.558, 0.728, 1.02, 0.19, 0.199)
          for (let l = -2; l <= 2; l++)
            m.stone(p.pick([0xe32335, 0x319545, 0xf84270]), l * 0.178, 0.704, 0.756, 0.165, 0.2, 0.133, 5)
        }
      }
    }
    if (shop && j === 0) {
      const base = p.pick([0x006660, 0x6d2b33, 0x365784, 0x573522]),
        n = Math.max(2, Math.floor(span / 2.92))
      const wide = (span - 0.369) / n
      for (let k = 0; k < n; k++) {
        const x = (k + 0.5 - n * 0.5) * wide
        t.block(base, x, 1.12, z + 0.112, wide - 0.085, 2.246, 0.244)
        t.pane(night ? 0xffc473 : 0x26455a, x, 1.122, z + 0.24, wide - 0.328, 1.742, night ? GLOW : GLASS)
        t.block(cream, x, 1.161, z + 0.254, 0.076, 1.781, 0.064)
        if (k > 0) awning(t, x, 2.256, z + 0.247, wide - 0.11, base)
        else t.pane(0xfff0b1, x + 0.244, 0.877, z + 0.283, 0.049, 0.371)
      }
    }
  }
  return h
}
export function cafe(p, n = 2, c = 0xcb291b) {
  for (let i = 0; i < n; i++) {
    const z = p.at((i - (n - 1) * 0.5) * 2.897, 0, 0, i * 0.36)
    z.tower(0x584334, 0, 0.888, 0, 0.041, 0.071, 2.002, 7)
    z.tower(0x995f3a, 0, 0.835, 0, 0.67, 0.632, 0.086, 12)
    z.tower(0x5c4144, 0, 0.026, 0, 0.247, 0.279, 0.104, 8)
    for (let k = 0; k < 4; k++) {
      const q = z.at(0, 0, 0, k * HALF)
      q.block(0xa46039, 0, 0.49, 0.921, 0.512, 0.077, 0.45, WOOD)
      q.block(0xb7743b, 0, 0.79, 1.118, 0.503, 0.591, 0.076, WOOD)
      for (const s of both) q.block(0x5b4640, 0.198 * s, 0.247, 0.949, 0.048, 0.541, 0.384)
    }
    for (let j = 0; j < 12; j++) {
      const a = (j * TAU) / 12,
        b = ((j + 1) * TAU) / 12,
        w = 1.33,
        col = j % 2 ? 0xfff3d3 : c
      const at = (r, y, k) => [r * Math.sin(k), y, r * Math.cos(k)]
      z.tri(col, at(w, 2.055, a), at(w, 2.055, b), [0, 2.636, 0])
      z.quad(col, at(w, 1.904, a), at(w, 1.904, b), at(w, 2.055, b), at(w, 2.055, a))
    }
  }
}
