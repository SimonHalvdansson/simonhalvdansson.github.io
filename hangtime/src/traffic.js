import { group } from './kit.js'
import { start, both, GLASS, GLOW } from './model.js'
const tyre = 0x182235,
  metal = 0xd7dfde,
  screen = 0x214467
export const paint = [0xf9edca, 0x3679b1, 0xcb3935, 0xeb8d27, 0x1ba79a, 0x7189a1, 0xe7ddca, 0x273652]
export function car(b, x, y, z, ang = 0, col = 0xef5f2d, scale = 1) {
  const g = b.at(x, y, z, ang, scale),
    estate = b.r() > 0.56
  g.block(tyre, 0, 0.26, 0, 3.35, 0.27, 1.31)
  g.block(col, 0, 0.575, 0, 3.64, 0.647, 1.55)
  g.block(screen, -0.112, 1.085, 0, 2.292, 0.475, 1.38, GLASS)
  g.block(col, -0.18, 1.35, 0, 2.322, 0.134, 1.423)
  for (const s of both) {
    g.block(metal, 1.815 * s, 0.396, 0, 0.075, 0.127, 1.492)
    g.block(col, -0.098, 1.106, s * 0.686, 0.089, 0.482, 0.047)
    g.block(col, -1.268, 1.106, s * 0.686, 0.093, 0.48, 0.071)
    for (const i of both) {
      g.block(s > 0 ? 0xfff7ca : 0xff2b14, s * 1.825, 0.694, i * 0.516, 0.05, 0.177, 0.346, GLOW)
      g.block(tyre, s * 1.14, 0.28, i * 0.754, 0.556, 0.54, 0.178)
      g.pane(metal, s * 1.14, 0.28, i * 0.847, 0.232, 0.236)
    }
    g.block(col, 0.85, 0.935, s * 0.776, 0.179, 0.124, 0.18)
    if (estate) g.block(tyre, -0.134, 1.485, s * 0.529, 1.88, 0.067, 0.064)
  }
}
export function bus(b, x, y, z, ang = 0, col = 0x82b724, scale = 1, train = false) {
  const g = b.at(x, y, z, ang, scale)
  g.block(tyre, 0, 0.31, 0, 8.964, 0.424, 1.936)
  g.block(col, 0, 1.266, 0, 9.24, 1.945, 2.105)
  g.block(0xfaf6e4, 0, 2.31, 0, 9.265, 0.216, 2.126)
  g.block(0xb9c9cf, -1, 2.484, 0, 4.2, 0.194, 1.479)
  for (const s of both) {
    g.block(screen, 4.614 * s, 1.532, 0, 0.077, 1.205, 1.994, GLASS)
    g.block(0x102344, 4.673 * s, 2.056, 0, 0.044, 0.266, 1.506)
    g.block(0xffce40, 4.699 * s, 2.072, 0.152, 0.017, 0.066, 0.856, GLOW)
    g.block(0xe8cc7f, 4.644 * s, 0.51, 0, 0.11, 0.12, 2.047)
    for (let j = 0; j < 10; j++) {
      const d = j === 4 || j === 8 || j === 9,
        dx = (j - 4.5) * 0.914
      g.pane(d ? 0x112841 : screen, dx, d ? 1.25 : 1.566, s * 1.063, 0.85, d ? 1.738 : 1.086, GLASS)
      if (d) g.block(metal, dx, 1.24, s * 1.077, 0.039, 1.569, 0.023)
      else g.pane(train ? 0xc3f8ff : 0xbadadb, dx, 1.851, s * 1.076, 0.694, 0.225, train ? GLOW : 0)
    }
    g.block(0xfddf4b, -0.265, 0.708, s * 1.072, 2.099, 0.121, 0.046)
    for (const i of both) {
      g.block(s > 0 ? 0xfff7ca : 0xff3b10, s * 4.63, 0.771, i * 0.759, 0.074, 0.173, 0.29, GLOW)
      const p = g.at(i * 3.1, 0.372, s * 1.027)
      p.arch(tyre, 0, 0, 0, 0.254, 0.215, 0.253, 10)
      p.block(0x4c596d, 0, 0, 0, 0.387, 0.376, 0.233)
      p.block(metal, 0, 0, s * 0.119, 0.172, 0.168, 0.026)
    }
  }
}
export function cycleRack(b, x, y, z, count = 5, angle = 0, s = 1) {
  const g = b.at(x, y, z, angle, s),
    w = count * 0.636
  g.block(0xb7b8b4, 0, 0.46, 0, w, 0.05, 0.087)
  for (const i of both) g.block(0x8b9d9e, i * w * 0.5, 0.233, 0, 0.066, 0.495, 0.065)
  for (let k = 0; k < count; k++) {
    const p = g.at(
      (k - (count - 1) * 0.5) * 0.633,
      0,
      k % 3 === 1 ? -0.71 : 0.68,
      (k % 3 === 1 ? -0.5 : 0.5) * Math.PI + 0.17 * g.r()
    )
    const color = g.pick(paint)
    for (const i of both) {
      p.arch(tyre, i * 0.591, 0.366, 0, 0.34, 0.05, 0.05, 10)
      p.beam(color, [i * 0.591, 0.366, 0], [i * 0.255, 0.825, 0], 0.055)
      p.beam(metal, [i * 0.591, 0.089, 0], [i * 0.591, 0.636, 0], 0.013)
      p.beam(metal, [i * 0.591 - 0.314, 0.366, 0], [i * 0.591 + 0.314, 0.366, 0], 0.013)
    }
    p.beam(color, [-0.591, 0.366, 0], [0, 0.34, 0], 0.05)
    p.beam(color, [-0.29, 0.932, 0], [0, 0.34, 0], 0.062)
    p.beam(color, [0.284, 0.795, 0], [0, 0.34, 0], 0.054)
    p.beam(color, [-0.216, 0.803, 0], [0.255, 0.825, 0], 0.061)
    p.beam(metal, [0.591, 0.366, 0], [0.213, 1.008, 0], 0.041)
    p.block(tyre, -0.293, 0.945, 0, 0.291, 0.08, 0.22)
    p.block(tyre, 0.237, 1.002, 0, 0.07, 0.08, 0.481)
  }
}
export function moving(b, root, animate, fn, move) {
  const g = group(root),
    piece = start(g, b.buf.material, 83545)
  fn(piece)
  piece.end()
  g.traverse((o) => o.layers.disable(7))
  animate.push((t) => move(g, t))
  move(g, 0)
  return g
}
export function drive(
  b,
  root,
  animate,
  from,
  to,
  speed,
  col,
  style = 'car',
  scale = 1,
  phase = 0.21,
  y = 0.08
) {
  const [x, z] = from,
    [u, v] = to,
    a = Math.atan2(z - v, u - x),
    d = Math.hypot(u - x, v - z)
  return moving(
    b,
    root,
    animate,
    (p) => {
      if (style === 'train') for (let j = 0; j < 4; j++) bus(p, -j * 9.56, 0, 0, 0, col, 1, true)
      else if (style === 'tram') for (let j = 0; j < 3; j++) bus(p, -j * 9.49, 0, 0, 0, col, 1, true)
      else (style === 'bus' ? bus : car)(p, 0, 0, 0, 0, col)
    },
    (g, t) => {
      const k = ((t * speed) / d + phase) % 1
      g.position.set(x + (u - x) * k, y, z + (v - z) * k)
      g.rotation.y = a
      g.scale.setScalar(scale)
    }
  )
}
