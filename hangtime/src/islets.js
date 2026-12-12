// Miniatures on the travel globe. Every vertex is local to a patch of
// spherical ocean. The seven courts keep the colors of their full-size sets.
import { T, TAU, group, matte } from './kit.js'
import { start, both, tint, GLOW, HALF, LEAF } from './model.js'
import { courts } from './court.js'
import { rng } from './sim.js'

export const R = 7.36,
  STEP = TAU / 7
export const latitudes = [0.25, 0.352, 0.197, 0.409, 0.221, 0.328, 0.204]
const winter = 0xf8fcff,
  ivory = 0xfff3ce,
  steel = 0x29374b,
  gold = 0xffb91b,
  water = 0x04ccde
const clay = 0xb8592b,
  grass = 0x85b924,
  firGreen = 0x127151,
  sand = 0xfed284
const sun = 0xffd957,
  teal = 0x02baa9,
  rose = 0xe94539

export function onPlanet(parent, lon, lat, d = R) {
  const g = group(parent)
  g.rotation.set(HALF - lat, lon, 0, 'YXZ')
  g.position.set(0, d, 0).applyQuaternion(g.quaternion)
  return g
}
function coast(b, w, d, ground, scale = 1) {
  const n = 36,
    k = [...Array(n)].map((_, i) => 1 + 0.072 * Math.sin((i * 5 * TAU) / n) + 0.072 * b.r())
  const h = 0.224 * scale
  function point(i, height, r) {
    const a = (i * TAU) / n,
      x = w * Math.sin(a) * r * k[i % n],
      z = d * Math.cos(a) * r * k[i % n]
    return [x, height ?? Math.sqrt(R * R - x * x - z * z) - R + 0.033, z]
  }
  const sea = ground === winter ? 0x96e8f8 : 0x62f3de
  const rings = [
    [null, 1.162, water],
    [null, 1.098, sea],
    [null, 1.063, 0x00e4ec],
    [null, 0.994, 0xe5fffb],
    [-0.44 * scale, 0.991, 0x865548],
    [-0.152 * scale, 0.993, ground === winter ? 0x8ea2c6 : 0xd99057],
    [0.019 * scale, 0.976, ground === winter ? 0xa1b2c7 : 0xf0a750],
    [0.124 * scale, 0.956, ground === winter ? 0xe4f6f8 : sand],
    [h, 0.922, ground === winter ? winter : 0xbcd737]
  ]
  for (let j = 1; j < rings.length; j++) {
    const [prev, s] = rings[j - 1],
      [y, r, c] = rings[j]
    for (let i = 0; i < n; i++) {
      const p = point(i, prev, s),
        q = point(i + 1, prev, s)
      const a = point(i + 1, y, r),
        f = point(i, y, r)
      const code = j < 4 ? GLOW : 0
      b.quad(tint(c, 0.852 + b.r() * 0.227), p, q, a, f, code)
      if (j === rings.length - 1) b.tri(tint(ground, 0.984 + b.r() * 0.034), f, a, [0, h, 0])
    }
  }
  for (let i = 0; i < n; i += 2) {
    const [x, , z] = point(i, 0, 0.963)
    const s = (0.063 + 0.123 * b.r()) * scale
    b.stone(ground === winter ? 0xdfeaf4 : 0xd68e5b, x, -0.036, z, s, s * 1.217, s, 6)
  }
  // Fringing rocks and short disconnected whitecaps follow the sphere.
  const surf = (angle, r) => {
    const x = w * Math.sin(angle) * r,
      z = d * Math.cos(angle) * r
    return [x, Math.sqrt(R * R - x * x - z * z) - R + 0.054, z]
  }
  for (let j = 0; j < 28 * scale; j++) {
    const a = b.r() * TAU,
      r = 1.116 + b.r() * 0.137
    const len = 0.033 + b.r() * 0.155
    const p = surf(a, r),
      q = surf(a + len * 0.5, r + 0.013),
      t = surf(a + len, r)
    const c = b.pick([0x57ffef, 0xdeffff, 0x43f0ee])
    b.beam(c, p, q, 0.019 * scale, 0.013 * scale, GLOW)
    b.beam(c, q, t, 0.017 * scale, 0.01 * scale, GLOW)
    if (j % 4 === 1) {
      const size = (0.079 + b.r() * 0.107) * scale
      b.stone(
        ground === winter ? 0xd7edf8 : 0xebae65,
        p[0],
        p[1] - 0.017,
        p[2],
        size,
        size * 0.824,
        size * 0.767,
        6
      )
    }
  }
  return b.at(0, h, 0)
}
function pine(b, x, z, s = 1, snow = false) {
  const g = b.at(x, 0, z, 0, s)
  g.oval(snow ? 0xadbecd : 0x668523, 0, 0.007, 0, 0.127, 0.102, 8)
  g.tower(0x633624, 0, 0.139, 0, 0.018, 0.031, 0.337, 6)
  for (let j = 0; j < 3; j++) {
    const r = 0.169 - 0.032 * j,
      h = 0.253 + j * 0.114
    g.tower([0x145842, 0x197347, 0x60a444][j], 0, h, 0, 0, r, 0.318, 7)
    if (snow) g.tower(winter, 0, h + 0.056, 0, 0.004, r * 0.78, 0.267, 7)
  }
}
function broad(b, x, z, s = 1, pink = false) {
  const g = b.at(x, 0, z, 0, s)
  g.oval(0x6c962c, 0, 0.007, 0, 0.192, 0.185, 10)
  g.beam(0x774823, [0, 0, 0], [0, 0.325, 0], 0.048)
  for (let i = 0; i < 3; i++) {
    const a = i * 2.183,
      r = 0.153 + 0.045 * g.r()
    g.stone(
      pink ? [0xf881af, 0xffb6bb, 0xffd8dc][i] : [0x429138, 0x85bc29, 0x9dd428][i],
      Math.sin(a) * 0.095,
      0.299 + 0.092 * i,
      Math.cos(a) * 0.094,
      r,
      r * 1.18,
      r,
      6,
      LEAF
    )
  }
}
function gable(g, w, d, h, c, roof = steel, r = 0.199) {
  for (const s of both) {
    const k = w * 0.5 + 0.051,
      f = d * 0.5 + 0.05
    g.tri(c, [s * w * 0.5, h, -d * 0.5], [s * w * 0.5, h, d * 0.5], [s * w * 0.5, h + r, 0])
    g.quad(roof, [-k * s, h, s * f], [k * s, h, s * f], [k * s, h + r, 0], [-k * s, h + r, 0])
    g.beam(roof, [s * k, h, -f], [s * k, h + r, 0], 0.041)
    g.beam(roof, [s * k, h, f], [s * k, h + r, 0], 0.041)
    g.block(tint(roof, 0.65), 0, h, s * f, w + 0.127, 0.036, 0.037)
  }
  g.block(tint(roof, 1.61), 0, h + r, 0, w + 0.127, 0.034, 0.04)
}
function house(g, c = rose, stories = 1, roof = steel, wide = 1, n = 3) {
  const w = 0.633 * wide,
    d = 0.491,
    h = 0.34 + stories * 0.169
  const nordic = stories === 1
  g.block(0x6a635c, 0, 0.062, 0, w + 0.044, 0.122, d + 0.027)
  g.block(c, 0, h * 0.5 + 0.032, 0, w, h - 0.064, d)
  for (const s of both) {
    const front = g.at(0, 0, 0, s < 0 ? Math.PI : 0)
    front.block(ivory, w * 0.5 - 0.009, h * 0.5, 0.249, 0.03, h, 0.025)
    front.block(ivory, 0, h - 0.037, 0.249, w + 0.03, 0.046, 0.037)
    for (let i = 0; i < n; i++)
      for (let k = 0; k < stories; k++) {
        const x = ((i - (n - 1) * 0.5) * w * 0.824) / n,
          y = h - 0.147 - k * 0.172
        const lit = (i + k + s) % 3 === 1
        front.pane(ivory, x, y, 0.25, 0.111, 0.134)
        front.pane(lit ? sun : 0x304059, x, y, 0.252, 0.081, 0.104, lit ? GLOW : 0)
        if (nordic) front.pane(ivory, x, y, 0.253, 0.011, 0.108)
      }
    front.pane(ivory, 0, 0.16, 0.253, 0.141, 0.248)
    front.pane(nordic ? 0x61321f : 0x4e332f, 0, 0.154, 0.255, 0.094, 0.209)
    for (let k = 0; k < stories; k++)
      for (const z of [-0.097, 0.111])
        g.block(0x2c4057, s * (w / 2 + 0.001), h - 0.147 - k * 0.174, z, 0.008, 0.117, 0.095)
  }
  gable(g, w, d, h, c, roof, nordic ? 0.211 : 0.143)
  g.block(0x653a38, w * 0.199, h + 0.162, -0.08, 0.086, 0.328, 0.077)
  g.block(0x432a31, w * 0.199, h + 0.328, -0.08, 0.115, 0.046, 0.115)
}
function spire(b, x, z, h, roof = steel) {
  b.tower(ivory, x, h * 0.5, z, 0.199, 0.215, h, 8)
  b.tower(steel, x, h * 0.891, z, 0.202, 0.201, 0.112, 8)
  b.tower(roof, x, h + 0.195, z, 0.016, 0.269, 0.431, 8)
  b.tower(gold, x, h + 0.475, z, 0.011, 0.011, 0.216, 7)
  b.round(sun, x, h + 0.582, z, 0.039)
}
function flag(g, x, z, swede = true) {
  g.tower(steel, x, 0.526, z, 0.012, 0.017, 1.056, 7)
  g.block(swede ? 0x067ed8 : 0xbb1b32, x + 0.185, 0.923, z, 0.359, 0.219, 0.023)
  g.block(swede ? sun : 0xffffff, x + 0.127, 0.923, z, 0.046, 0.222, 0.029)
  g.block(swede ? sun : 0xffffff, x + 0.185, 0.927, z, 0.359, 0.043, 0.029)
}
function miniature(b, id) {
  const c = courts[id],
    g = b.at(0.279, 0.084, 1.171, -0.145, 0.819)
  g.block(0x5e372a, 0, -0.081, 0, 1.183, 0.159, 1.447)
  for (const s of both) {
    g.block(parseInt((s > 0 ? c.near : c.far).slice(1), 16), 0, 0.018, s * 0.355, 1.124, 0.064, 0.711)
    g.block(0xfffdf0, 0, 0.058, s * 0.61, 0.982, 0.017, 0.023)
    g.block(0xfffdf0, s * 0.48, 0.057, 0, 0.026, 0.016, 1.24)
    g.tower(0xffdc78, s * 0.524, 0.179, 0, 0.026, 0.026, 0.372, 8)
    for (const d of both) {
      g.tower(0xff5743, s * 0.541, 0.012, d * 0.66, 0.042, 0.047, 0.23, 8)
      g.tower(ivory, s * 0.541, 0.113, d * 0.66, 0.043, 0.05, 0.069, 8)
    }
  }
  for (let k = -5; k <= 5; k++) g.block(steel, k * 0.09, 0.206, 0, 0.012, 0.234, 0.012)
  for (let k = 0; k < 5; k++)
    g.block(k === 4 ? ivory : steel, 0, 0.127 + k * 0.052, 0, 1.041, k === 4 ? 0.037 : 0.012, 0.018)
  g.round(winter, 0.123, 0.52, 0.272, 0.087)
}
function sodermalm(b) {
  b.path(
    0xf3c48a,
    [
      [-1.81, -0.045],
      [-0.15, 0.34],
      [1.682, 0.196]
    ],
    0.313,
    0.021
  )
  for (let i = 0; i < 5; i++) {
    const g = b.at((i - 2) * 0.695, 0, -0.391 - 0.256 * Math.cos(i * 1.51), i * 0.147 - 0.26)
    house(g, [0xd96833, 0xffae19, 0xf66433, 0xffcb48, 0xf09417][i], i % 2 ? 3 : 2)
  }
  const c = b.at(0.279, 0, -0.829)
  c.tower(ivory, 0, 0.674, 0, 0.365, 0.365, 1.336, 12)
  c.tower(steel, 0, 1.371, 0, 0.414, 0.418, 0.128, 14)
  c.round(0x204b56, 0, 1.474, 0, 0.396, 0.393, 0.396, 16, 9)
  for (let j = 0; j < 8; j++) c.at(0, 0, 0, (j * TAU) / 8).pane(0x383955, 0, 1.148, 0.366, 0.116, 0.246)
  c.tower(steel, 0, 1.989, 0, 0.013, 0.084, 0.387, 10)
  c.round(gold, 0, 2.173, 0, 0.054)
  spire(b, -0.676, -0.874, 1.112)
  for (const i of both) {
    broad(b, i * 1.732, 0.11, 0.854)
    broad(b, i * 1.121, 0.478, 0.961)
  }
  const f = b.at(-0.96, 0.033, 0.665, -0.46, 0.84)
  f.block(steel, 0, 0.088, 0, 0.812, 0.137, 0.273)
  f.block(winter, 0, 0.226, 0, 0.776, 0.191, 0.258)
  for (let k = 0; k < 5; k++) f.pane(0x08708e, (k - 2) * 0.142, 0.226, 0.131, 0.112, 0.09)
  f.block(sun, 0, 0.397, 0, 0.116, 0.187, 0.117)
}
function campus(b) {
  const red = 0x9d422d
  for (const s of both) {
    const g = b.at(1.14 * s, 0, -0.197, -s * 0.73)
    house(g, red, 2, 0x283753, 1.934, 5)
    g.block(ivory, 0, 0.811, 0, 0.783, 0.04, 0.376)
    for (let j = 0; j < 4; j++) g.block(steel, (j - 1.5) * 0.171, 0.833, 0.025, 0.157, 0.031, 0.294)
    broad(b, 1.624 * s, 0.46, 0.95, true)
    broad(b, 1.411 * s, -0.77, 0.927, false)
    broad(b, 1.05 * s, 0.823, 0.848, s < 0)
  }
  const m = b.at(-0.114, 0, -1.087)
  house(m, 0xd77452, 3, 0x526274, 2.033, 6)
  m.block(ivory, 0, 1.107, 0, 0.441, 0.198, 0.252)
  m.block(0x386998, 0, 1.237, 0, 0.193, 0.048, 0.124)
  b.oval(0x48a7c6, 0, 0.011, 0.458, 0.793, 0.687)
  b.oval(water, 0, 0.016, 0.461, 0.667, 0.617)
  for (let j = 0; j < 6; j++) b.block(sand, -0.986 + j * 0.361, 0.019, -0.106, 0.343, 0.011, 0.177)
  const redBox = b.at(-0.593, 0.027, 0.375)
  redBox.block(0xde2323, 0, 0.264, 0, 0.243, 0.518, 0.235)
  for (let i = -1; i <= 1; i++)
    for (let j = 0; j < 5; j++) redBox.pane(0x204565, 0.071 * i, 0.12 + j * 0.077, 0.12, 0.054, 0.059)
  redBox.block(0xec2731, 0, 0.536, 0, 0.289, 0.04, 0.286)
  flag(b, 0.82, 0.337)
}
function quays(b, style) {
  // Path to the court, tiny stacks of mooring piles and tree-lined shores.
  const snow = style === 3,
    night = style === 5
  const path = snow ? 0xbfdbeb : night ? 0xa32fd6 : 0xffd699
  b.path(
    path,
    [
      [-1.764, 0.21],
      [-1.182, 0.384],
      [-0.432, 0.315],
      [0.294, 0.409],
      [1.117, 0.298],
      [1.676, 0.14]
    ],
    0.161,
    0.031
  )
  const pier = b.at(-0.873, 0.033, 0.961, 0.541)
  pier.block(0x643424, 0, 0.041, 0, 0.413, 0.077, 0.84)
  for (let j = -4; j <= 4; j++)
    pier.block(j % 2 ? 0xdb9556 : 0xfbc37f, 0, 0.093, 0.092 * j, 0.424, 0.04, 0.087)
  for (const s of both)
    for (const d of both) {
      pier.tower(0x642b22, s * 0.174, 0.157, 0.327 * d, 0.029, 0.034, 0.267, 7)
      pier.tower(0xffddad, s * 0.174, 0.285, 0.327 * d, 0.038, 0.038, 0.061, 7)
    }
  for (let k = 0; k < 43; k++) {
    const a = k * 2.331,
      w = 1.736 + b.r() * 0.269,
      d = 1.204 + b.r() * 0.214
    const x = w * Math.sin(a),
      z = d * Math.cos(a)
    if (z > 1.08 && ((x > -0.26 && x < 1) || (x < -0.617 && x > -1.2))) continue
    const s = 0.064 + 0.087 * b.r(),
      c = night ? 0xdd55dd : snow ? 0xc7ddf8 : b.pick([0x41a02e, 0x3e913b, 0x8fcb20])
    b.stone(c, x, 0.097, z, s, s + 0.029, s, 5)
    if (!snow && k % 3 === 1) b.stone(k % 4 ? 0xffe153 : ivory, x, 0.189, z, 0.067, 0.058, 0.039, 5)
  }
  for (const s of both) {
    const g = b.at(s * 1.002, 0.027, 0.767)
    g.tower(steel, 0, 0.166, 0, 0.017, 0.023, 0.343, 6)
    g.round(sun, 0, 0.347, 0, 0.069, 0.072, 0.069, 7, 4, GLOW)
    g.tower(steel, 0, 0.417, 0, 0.019, 0.08, 0.079, 6)
  }
}
function summery(b) {
  for (const [x, z, a, s] of [
    [-0.841, -0.128, 0.097, 1.08],
    [0.799, -0.268, -0.511, 1.213],
    [0.257, -1.045, 0.129, 0.834]
  ])
    house(b.at(x, 0, z, a, s))
  for (let j = 0; j < 17; j++) {
    const a = (j + 1.856) * 0.265
    pine(b, Math.sin(a) * 1.594, Math.cos(a) * 1.06, 0.81 + b.r() * 0.73)
  }
  b.block(sand, -0.805, 0.023, 0.875, 0.562, 0.067, 0.914)
  for (let i = 0; i < 9; i++) b.block(0xb56a3c, -0.805, 0.061, 0.495 + 0.102 * i, 0.563, 0.031, 0.091)
  flag(b, -0.187, -0.255)
}
function college(b) {
  const sandstone = 0x8d8783
  house(b.at(0, 0, -0.521), sandstone, 3, winter, 2.85, 8)
  for (const s of both) {
    const g = b.at(s * 0.951, 0, -0.364)
    g.block(sandstone, 0, 0.567, 0, 0.523, 1.126, 0.433)
    g.block(ivory, 0, 1.166, 0, 0.568, 0.086, 0.49)
    for (let k = -1; k < 2; k++) g.pane(0x382f43, k * 0.118, 0.921, 0.226, 0.066, 0.261)
    g.tower(steel, 0, 1.473, 0, 0.018, 0.375, 0.615, 4, 0)
    g.tower(winter, 0, 1.578, 0, 0.016, 0.313, 0.501, 4)
    for (let k = -1; k < 2; k++) pine(b, s * (1.522 + k * 0.132), k * 0.436, 1.386 - 0.129 * k, true)
    pine(b, 1.061 * s, 0.778, 1.059, true)
  }
  spire(b, 0, -0.758, 1.107)
  b.pane(0x431e14, 0, 0.316, -0.232, 0.339, 0.502)
  b.arch(ivory, 0, 0.519, -0.211, 0.201, 0.049, 0.061, 12, 0, Math.PI)
  flag(b, -0.433, 0.23, false)
}
function finance(b) {
  b.oval(0x205457, 0, 0.014, 0.021, 1.716, 1.234)
  for (let i = -1; i < 2; i++) {
    const g = b.at(i * 0.776, 0.013, -0.548 + i * 0.091, -i * 0.162),
      h = 1.85 - Math.abs(i) * 0.578
    g.block(0x0d3248, 0, h / 2, 0, 0.609, h, 0.528)
    for (let k = 1; k < 12 - Math.abs(i) * 4; k++) {
      g.block(k % 3 ? 0x37b5c0 : 0xffcd53, 0, k * 0.148, 0, 0.631, 0.081, 0.55, GLOW)
    }
    for (let j = -2; j <= 2; j++) g.block(steel, j * 0.129, h * 0.5, 0, 0.026, h, 0.553)
    g.block(gold, 0, h + 0.019, 0, 0.638, 0.04, 0.55)
  }
  b.block(ivory, -0.779, 0.476, 0.268, 1.243, 0.713, 0.08)
  for (let j = 0; j < 5; j++)
    b.block(0x047357, -1.155 + j * 0.172, 0.298 + j * 0.034, 0.325, 0.112, 0.146 + j * 0.068, 0.037)
  b.beam(0xff7424, [-1.2, 0.381, 0.355], [-0.271, 0.763, 0.355], 0.053)
  for (const s of both) for (let j = 0; j < 3; j++) broad(b, 1.48 * s, 0.587 - j * 0.496, 0.78)
}
function music(b) {
  b.oval(0x352254, 0, 0.007, 0.021, 1.782, 1.329)
  for (let j = 0; j < 3; j++)
    b.arch(
      [0xff75db, 0x954ded, 0x6cfcff][j],
      0,
      0.005,
      -0.578,
      1.119 + j * 0.13,
      0.046,
      0.066,
      48,
      0,
      Math.PI,
      GLOW
    )
  for (const s of both) {
    const g = b.at(1.113 * s, 0, 0.057, -s * 0.316)
    g.block(steel, 0, 0.836, 0, 0.736, 1.642, 0.138)
    g.pane(s > 0 ? 0x7135ca : 0xffc175, 0, 0.84, 0.087, 0.633, 1.407, GLOW)
    for (let j = 0; j < 3; j++) {
      g.pane(0x24264d, 0.001, 0.471 + j * 0.361, 0.093, 0.531, 0.257)
      g.pane(0x36d6cf, 0.091, 0.526 + j * 0.361, 0.094, 0.212, 0.042, GLOW)
    }
  }
  for (let i = -7; i <= 7; i++) {
    const h = 0.469 + 0.328 * Math.sin(i * 0.868)
    b.block(i % 2 ? 0xff6099 : 0xf8acff, i * 0.083, h * 0.5, 0.093, 0.069, h, 0.161, GLOW)
  }
}
function gymnasium(b) {
  house(b.at(-0.521, 0, -0.242, 0.214, 1.037), 0xffb544, 2, 0x4b5359, 2.58, 7)
  const globe = b.at(0.742, 0, -0.58)
  globe.round(0xf4f8fd, 0, 0.755, 0, 0.753, 0.797, 0.749, 26, 17)
  globe.arch(steel, 0, 0.751, 0.214, 0.737, 0.035, 0.033, 21, 0, Math.PI)
  globe.round(0x649ab9, -0.379, 1.419, 0.251, 0.098)
  for (let j = 0; j < 7; j++) {
    const q = b.at(-1.576 + 0.474 * j, 0.0626, 0.61)
    q.block(steel, 0, 0, 0, 0.488, 0.126, 0.185)
    q.block(0x2583d9, 0, 0.187, 0, 0.472, 0.248, 0.155)
    for (let k = 0; k < 3; k++) q.pane(winter, (k - 1) * 0.137, 0.195, 0.083, 0.108, 0.113)
  }
  for (const s of both)
    for (let j = 0; j < 3; j++) {
      broad(b, 1.526 * s, 0.422 - j * 0.468, 0.938, j % 2)
    }
}
const landmarks = [sodermalm, campus, summery, college, finance, music, gymnasium]

function mountains(b, count, snow) {
  for (let j = 0; j < count; j++) {
    const a = j * 2.43,
      d = Math.sqrt(j) * 0.424,
      h = 0.318 + (0.52 + b.r()) * (1 - j / count)
    const x = d * Math.cos(a),
      z = d * Math.sin(a)
    const c = snow ? 0x8086a1 : 0x886954
    b.turn(
      c,
      x,
      0,
      z,
      [
        [0, 0.749, 0.699],
        [h * 0.42, 0.417, 0.388],
        [h * 0.676, 0.257, 0.191, 0x8c8191],
        [h * 0.67 + 0.092, 0.246, 0.201, winter],
        [h, 0, 0, winter]
      ],
      7
    )
  }
}
function archipelago(b, style) {
  const snow = style === 3,
    flora = style === 1
  const g = coast(b, 1.512, 1.141, snow ? winter : 0x91bc33, 0.806)
  if (style === 0 || style === 3) mountains(g, 5, snow)
  if (style === 1) {
    const mill = g.at(0.066, 0, -0.197, 0.373)
    mill.tower(0xea6c36, 0, 0.468, 0, 0.168, 0.298, 0.944, 12)
    mill.tower(steel, 0, 1.037, 0, 0.031, 0.27, 0.264, 12)
    for (let i = 0; i < 4; i++) {
      const a = i * HALF + 0.623
      const pt = (d) => [Math.cos(a) * d, 0.811 + Math.sin(a) * d, 0.248]
      mill.beam(0xfff8cb, pt(0.169), pt(0.766), 0.129, 0.037)
      mill.beam(0xffe8bb, pt(0), pt(0.744), 0.033, 0.059)
    }
    mill.round(rose, 0, 0.811, 0.279, 0.097)
  }
  if (!snow) {
    house(g.at(-0.453, 0, 0.399, 0.218, 0.79))
    if (!flora) house(g.at(0.583, 0, 0.243, -0.561, 0.752), ivory, 1, clay)
  }
  for (let k = 0; k < 8; k++) {
    const a = k * 0.619 + 0.926
    const x = Math.sin(a) * 1.12,
      z = Math.cos(a) * 0.72
    if (snow || !flora) pine(g, x, z, 0.796 + g.r() * 0.382, snow)
    else broad(g, x, z, 0.796 + g.r() * 0.382, k === 3)
  }
}
function outcrop(g, snow = false) {
  const b = coast(g, 0.654, 0.497, snow ? winter : 0x8fbe34, 0.436)
  if (!snow && b.r() > 0.4) house(b.at(0, 0, 0, 0.43, 0.517))
  for (const s of both) pine(b, 0.36 * s, 0.071 * s, 0.54 + b.r() * 0.166, snow)
}
export function islets(world) {
  const rand = rng(1872)
  const mat = matte(0xffffff, { side: T.DoubleSide, roughness: 0.714 })
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader =
      'attribute vec4 tint; varying vec4 miniColor;\n' +
      shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n miniColor=tint;')
    shader.fragmentShader =
      'varying vec4 miniColor;\n' +
      shader.fragmentShader
        .replace(
          '#include <color_fragment>',
          `
        vec3 c=pow(miniColor.rgb,vec3(2.2));
        diffuseColor.rgb*=c;
        if(abs(miniColor.a*255.-1.)<.1)totalEmissiveRadiance+=c*.56;
      `
        )
        .replace(
          '#include <opaque_fragment>',
          `
        float halo=pow(1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.),3.);
        outgoingLight+=vec3(.018,.073,.121)*halo + c*vec3(.16,.13,.12);
        #include <opaque_fragment>`
        )
  }
  const Vnorm = (x, y, z) => {
    const m = Math.hypot(x, y, z) || 1
    return [x / m, y / m, z / m]
  }
  let all = 0
  function patch(lon, lat, build) {
    const site = onPlanet(world, lon, lat)
    const b = start(site, mat, 1024 + all++)
    build(b)
    b.end()
    // Lean the architecture gently towards the pole. This is a cabinet
    // projection in each island's own frame. It keeps the front facades
    // visible directly under the flight camera as well as on the horizon.
    site.traverse((o) => {
      if (!o.isMesh) return
      if (lat < 0.71) {
        const { position: p, normal: n } = o.geometry.attributes
        const k = lat < 0 ? 1.298 : 0.641
        for (let i = 0; i < p.count; i++) {
          const dy = Math.max(0, p.getY(i) - (lat < 0 ? 0.18 : 0.224))
          if (dy <= 0) continue
          p.setZ(i, p.getZ(i) - dy * k)
          const N = Vnorm(n.getX(i), n.getY(i) + n.getZ(i) * k, n.getZ(i))
          n.setXYZ(i, ...N)
        }
        o.geometry.computeBoundingSphere()
      }
      o.castShadow = true
      o.receiveShadow = true
    })
  }
  for (const [i, fn] of landmarks.entries()) {
    const lon = STEP * i
    patch(lon, latitudes[i], (b) => {
      const g = coast(b, 2.279, 1.792, i === 3 ? winter : i === 5 ? 0x7346c6 : grass)
      fn(g)
      quays(g, i)
      miniature(g, i)
    })
    patch(lon + STEP * 0.46, -0.262 - rand() * 0.189, (b) => archipelago(b, i % 4))
    patch(lon - STEP * 0.31, 0.774 + rand() * 0.092, (b) => outcrop(b, i === 3))
    patch(lon - STEP * 0.129, -0.158 - rand() * 0.064, (b) => outcrop(b))
    patch(lon - STEP * 0.41, 0.052, (b) => {
      const p = b.at(0, 0.047, 0, rand() * 2)
      p.block(0xe76235, 0, 0.033, 0, 0.414, 0.098, 0.183)
      p.tower(steel, 0, 0.276, 0, 0.013, 0.015, 0.461, 6)
      p.tri(winter, [-0.182, 0.14, 0], [-0.02, 0.14, 0], [-0.02, 0.497, 0])
      p.tri(0xffc332, [0.038, 0.141, 0], [0.216, 0.141, 0], [0.028, 0.422, 0])
    })
  }
  patch(0, 1.462, (b) => {
    const g = coast(b, 2.365, 1.944, winter)
    mountains(g, 16, true)
    for (let j = 0; j < 16; j++)
      pine(g, Math.sin(j * 1.906) * 1.766, Math.cos(j * 1.906) * 1.413, 0.833, true)
  })
  for (let j = 0; j < 5; j++) patch((j * TAU) / 5 + 0.21, 1.109, (b) => outcrop(b, true))
  patch(0, -1.198, (b) => mountains(coast(b, 2.89, 2.032, winter), 18, true))
  for (let i = 0; i < 6; i++) patch((i * TAU) / 6, -0.738, (b) => outcrop(b, i % 2))
}
