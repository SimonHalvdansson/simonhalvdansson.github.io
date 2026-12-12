// A compressed view from the water at Slussen. The tower, lift, bridge,
// spires, shopfronts and islands all have complete silhouettes in reverse.
import { visitor, pedestrian, friend } from './crowd.js'
import { TAU } from './kit.js'
import { both, HALF, WOOD, PAVE, GRASS, GLASS, GLOW } from './model.js'
import { campusBlock, glassHall, ventilate, suburbs, ridge } from './architecture.js'
import { plaster, tenement, awning, cafe } from './stad.js'
import { broadleaf, bushes, street, parkLamp, bench, fence } from './gardens.js'
import { cycleRack, drive, moving } from './traffic.js'

function cross(g, top) {
  const gold = 0xf8bc32
  g.round(gold, 0, top, 0, 0.159, 0.189, 0.159, 10, 5, GLOW)
  g.tower(gold, 0, top + 0.67, 0, 0.037, 0.06, 1.311, 8, GLOW)
  for (const a of [0, HALF]) g.at(0, 0, 0, a).block(gold, 0, top + 0.891, 0, 0.617, 0.074, 0.072, GLOW)
}
function clock(g, x, y, z, r, steel = 0x192337, gold = 0xffdd76) {
  const q = g.at(x, y, z, 0, r)
  q.arch(0xffedc3, 0, 0, 0.046, 1, 0.162, 0.17, 24)
  for (let j = 0; j < 24; j++) {
    const a = (j * TAU) / 24,
      t = ((j + 1) * TAU) / 24
    q.tri(steel, [0, 0, 0.052], [Math.cos(a), Math.sin(a), 0.052], [Math.cos(t), Math.sin(t), 0.052], GLOW)
    if (j % 2 === 0)
      q.beam(
        gold,
        [0.684 * Math.cos(a), 0.684 * Math.sin(a), 0.13],
        [0.868 * Math.cos(a), 0.868 * Math.sin(a), 0.13],
        0.066,
        0.076,
        GLOW
      )
  }
  q.beam(gold, [0, 0, 0.14], [0.425, 0.5, 0.14], 0.074, 0.067, GLOW)
  q.beam(gold, [0.027, 0.024, 0.151], [-0.414, 0.143, 0.151], 0.089, 0.068, GLOW)
}
function archlight(g, x, y, z, r, h, c, trim) {
  const q = g.at(x, y, z)
  q.pane(c, 0, h / 2, 0.026, r * 2, h, GLASS)
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 8,
      t = ((i + 1) * Math.PI) / 8
    q.tri(
      c,
      [0, h, 0.026],
      [r * Math.cos(a), h + r * Math.sin(a), 0.026],
      [r * Math.cos(t), h + r * Math.sin(t), 0.026],
      GLASS
    )
  }
  q.arch(trim, 0, h, 0.068, r + 0.044, 0.099, 0.111, 9, 0, Math.PI)
  for (const j of both) q.block(trim, j * (r + 0.049), h * 0.5, 0.062, 0.106, h, 0.125)
  q.pane(0x75818d, 0, h * 0.5, 0.092, 0.052, h + 0.09)
}
export function katarina(g) {
  const white = 0xfff5d7,
    yellow = 0xffcd5f,
    ink = 0x233044,
    light = 0x404659
  g.block(yellow, 0, 3.66, 0, 8.461, 7.32, 8.461)
  for (let j = 0; j < 4; j++) {
    const q = g.at(0, 0, 0, j * HALF)
    const nave = q.at(0, 0, 5)
    nave.block(yellow, 0, 2.511, 0, 5.464, 5.022, 5.62)
    ridge(nave.at(0, 0, 0, HALF), 5.699, 5.531, 5.02, 1.977, ink, yellow)
    nave.block(white, 0, 4.814, 2.741, 5.727, 0.307, 0.281)
    nave.block(white, 0, 0.203, 2.789, 5.655, 0.422, 0.334)
    for (const i of both) {
      nave.block(white, i * 2.497, 2.419, 2.858, 0.383, 4.681, 0.219)
      nave.beam(white, [i * 2.78, 5.11, 2.881], [0, 6.991, 2.881], 0.179)
      archlight(nave, i * 1.44, 1.09, 2.815, 0.478, 2.126, ink, white)
    }
    nave.block(ink, 0, 1.141, 2.869, 1.307, 2.28, 0.066)
    nave.block(white, 0, 2.35, 2.87, 1.61, 0.166, 0.296)
    clock(nave, 0, 5.72, 2.918, 0.48, light)
    const v = q.at(3.68, 0, 3.68)
    v.turn(
      white,
      0,
      0,
      0,
      [
        [0.15, 0.799],
        [7.01, 0.803],
        [7.308, 0.92],
        [7.486, 0.828],
        [9.09, 0.735],
        [9.163, 0.8],
        [9.291, 0.689],
        [10.066, 0.487, 0.487, ink],
        [10.79, 0.342, 0.342, ink],
        [11.29, 0, 0, ink]
      ],
      8
    )
    for (let l = 0; l < 8; l++) v.at(0, 0, 0, (l * Math.PI) / 4).pane(ink, 0, 8.166, 0.75, 0.261, 0.925)
    v.tower(0xecad25, 0, 11.396, 0, 0.031, 0.04, 0.59, 7)
  }
  g.block(white, 0, 7.142, 0, 8.66, 0.419, 8.691)
  const shade = 0.392699
  g.turn(
    yellow,
    0,
    0,
    0,
    [
      [7.32, 4.247],
      [8.081, 4.247],
      [8.32, 4.572, 4.572, white],
      [8.577, 4.431],
      [11.878, 4.427],
      [12.02, 4.649, 4.649, white],
      [12.351, 4.566, 4.566, white],
      [13.658, 4.384],
      [13.767, 4.53, 4.53, white]
    ],
    8,
    0,
    shade
  )
  for (let i = 0; i < 8; i++) {
    const t = g.at(0, 0, 0, (i * TAU) / 8)
    archlight(t, 0, 8.816, 4.095, 0.613, 1.961, ink, white)
    for (const k of both) t.block(white, k * 1.325, 10.184, 4.152, 0.251, 3.27, 0.313)
    if (i % 2 === 0) clock(t, 0, 13.365, 4.289, 0.971)
    else t.pane(0x3e4353, 0, 12.961, 4.289, 1.856, 0.449)
  }
  const rings = []
  for (let j = 0; j <= 11; j++) {
    const a = (j * Math.PI) / 22
    rings.push([13.797 + Math.sin(a) * 4.131, 4.257 * Math.cos(a)])
  }
  g.turn(ink, 0, 0, 0, rings, 32)
  for (let i = 0; i < 16; i++) {
    const k = g.at(0, 0, 0, (i * TAU) / 16)
    for (let j = 0; j < 10; j++) {
      const [h, r] = rings[j],
        [H, R] = rings[j + 1]
      k.beam(light, [0, h, r], [0, H, R], 0.053)
    }
    if (i % 2 === 0) {
      k.round(light, 0, 16.111, 3.485, 0.499, 0.582, 0.468, 8, 5)
      k.round(0x96bfdb, 0, 16.153, 3.782, 0.315, 0.339, 0.204, 8, 5)
    }
  }
  g.turn(
    ink,
    0,
    0,
    0,
    [
      [17.52, 1.793],
      [17.924, 1.793],
      [18.263, 1.397, 1.397, white],
      [20.32, 1.397, 1.397, white],
      [20.49, 1.528, 1.528, white],
      [20.882, 0.849],
      [23.423, 0.551],
      [23.799, 0.199],
      [24.198, 0]
    ],
    8,
    0,
    shade
  )
  for (let j = 0; j < 8; j++) {
    const v = g.at(0, 0, 0, (j * TAU) / 8)
    archlight(v, 0, 18.273, 1.311, 0.374, 1.226, ink, white)
    fence(v, [-0.693, 17.981, 1.611], [0.693, 17.981, 1.611], 0.483, ink, 0.042, 0.188)
  }
  cross(g, 24.184)
}
function gondolen(b, root, animate) {
  const gun = 0x1f3548,
    cream = 0xf0e1c5,
    beam = 0x4c6270,
    orange = 0xe7492f
  const x = 20.276,
    z = -24.59,
    base = 0.355,
    h = 11.394,
    yaw = 0.454,
    ratio = 0.836
  const g = b.at(x, base, z, yaw, ratio)
  for (const j of both)
    for (const i of both) {
      const t = g.at(j * 1.023, 0, i * 0.948)
      t.block(gun, 0, h * 0.51, 0, 0.199, h * 1.021, 0.197)
      t.block(0x94816b, 0, 0.32, 0, 0.473, 0.64, 0.469)
      t.block(cream, 0, 0.695, 0, 0.334, 0.093, 0.33)
      t.block(beam, 0, h - 0.83, 0, 0.287, 1.676, 0.304)
    }
  for (let k = 0; k < 4; k++) {
    const t = g.at(0, 0, 0, k * HALF)
    const a = k % 2 ? 0.96 : 1.024,
      r = k % 2 ? 1.023 : 0.948
    for (let j = 0; j < 5; j++) {
      const y = j * 1.963 + 0.632
      t.block(beam, 0, y, r, 2 * a, 0.103, 0.148)
      for (const i of both) t.beam(gun, [-i * a, y, r + 0.01], [i * a, y + 1.963, r + 0.01], 0.087, 0.081)
    }
  }
  for (const i of both) g.block(0x899195, i * 0.631, 5.681, -0.269, 0.07, 11.366, 0.048)
  g.block(0x324458, 0, 0.662, 0, 2.835, 1.297, 2.772)
  g.block(0xe6b557, 0, 1.407, 0, 2.91, 0.187, 2.89)
  moving(
    b,
    root,
    animate,
    (p) => {
      p.block(orange, 0, 0, 0, 1.493, 1.858, 1.58)
      p.block(0x2c5b73, 0, 0.169, 0, 1.517, 1.059, 1.602, GLASS)
      for (const i of both) p.block(cream, 0, 0.07, 0.809 * i, 0.069, 1.253, 0.038)
      p.block(cream, 0, 0.989, 0, 1.688, 0.122, 1.679)
      p.block(0xffda5d, 0, -0.654, 0, 1.57, 0.181, 1.611)
    },
    (c, t) => {
      c.position.set(
        x,
        base + ratio * (2.22 + Math.min(1, Math.max(0, 0.5 - 0.726 * Math.cos(t * 0.462))) * 6.58),
        z
      )
      c.scale.setScalar(ratio)
      c.rotation.y = yaw
    }
  )
  const span = 14.544
  g.block(gun, span / 2 - 1.628, h, 0, span + 2.981, 0.488, 3.277)
  g.block(0x152a3a, span / 2, h - 0.664, 0, span, 1.408, 2.55)
  g.block(0x152a3a, 0, h - 0.636, 0, 3.863, 1.843, 3.116)
  g.block(0xc3b69a, span / 2, h + 0.238, 0, span + 3.632, 0.163, 3.263)
  for (const i of both) {
    for (let j = 0; j < 15; j++) {
      const t = g.at(2.278 + j * 0.833, h - 0.663, i * 1.285)
      t.pane(j % 4 ? 0x45758b : 0xb1e4ed, 0, 0, 0, 0.749, 0.893, GLASS)
      t.block(beam, -0.396, 0, 0, 0.061, 0.941, 0.071)
    }
    fence(g, [-1.687, h + 0.289, 1.511 * i], [span, h + 0.289, 1.511 * i], 0.733, gun, 0.055, 0.961)
    const s = i > 0 ? g : g.at(0, 0, 0, Math.PI)
    s.sign('↑  ↓', 0, h - 0.583, 1.582, 3.342, 1.71, '#ffece0')
    s.block(gun, 7.953 * i, h + 0.802, 1.564, 10.632, 1.137, 0.129)
    s.sign('G O N D O L E N', 7.953 * i, h + 0.835, 1.645, 10.265, 1.109, '#fff7da', null, 844, 0.947)
    g.block(0xffcf6e, 7.981, h - 1.237, 1.33 * i, 12.26, 0.083, 0.104, GLOW)
  }
  glassHall(g, 0, h + 0.298, 0, 2.14, 2.285, 2.079, 0x5c98b4, gun)
  g.block(gun, 0, h + 2.758, 0, 2.647, 0.242, 2.52)
  g.block(gun, 0, h + 3.229, 0, 1.162, 0.788, 1.297)
  g.tower(gun, 0, h + 4.267, 0, 0.039, 0.066, 2.13, 8)
  g.block(0x0f283e, -1.473, h + 0.677, 0, 0.178, 0.988, 3.119)
  g.at(-1.58, h + 0.677, 0, -HALF).sign('21 °C', 0, 0, 0, 2.678, 0.873, '#fff7cd')
  // Staggered waterfront bays of Katarinahuset.
  const a = g.at(17.309, 0, -2.675)
  for (let i = 0; i < 4; i++) {
    const t = a.at(i * 6.6, 0, -(i % 2) * 1.41)
    campusBlock(t, 6.37, 9.865, 7, { c: 0xcdbfa5, ribbon: true, step: 1.519, finish: 0 })
    glassHall(t, 0, 11.183, 0, 5.79, 0.934, 7.808, 0x293b51, gun)
    if (i % 2) ventilate(t, 0, 12.24, 0, 4)
    else cafe(t.at(0, 12.278, 1.59), 2, 0x98251c)
  }
  campusBlock(g.at(17.47, 0, 1.085), 6.12, 2.49, 7, { c: 0xe5d9b9, ribbon: true, step: 1.553, finish: 0 })
  glassHall(g, 17.51, 11.397, 0.111, 5.377, 1.176, 3.176, 0x3c5065, gun)
}
export function lifeRing(p, x, y, z, r = 0.42) {
  const g = p.at(x, y, z, 0, r)
  for (let j = 0; j < 12; j++) {
    const a = (TAU * j) / 12,
      b = (TAU * (j + 1.165)) / 12
    g.beam(
      j % 3 ? 0xff4821 : 0xfff6de,
      [Math.cos(a), Math.sin(a), 0],
      [Math.cos(b), Math.sin(b), 0],
      0.411,
      0.287
    )
  }
}
export function timberDock(g, length = 9, width = 2.61) {
  const n = Math.floor(length / 0.31)
  g.block(0x51342b, 0, -0.226, 0, length, 0.337, width - 0.16, WOOD)
  for (let j = 0; j < n; j++) {
    const x = ((j + 0.5 - n / 2) * length) / n
    g.block(g.pick([0xc58a53, 0xac6a35, 0xb67642, 0xcd8d4d]), x, 0, 0, length / n - 0.016, 0.154, width, WOOD)
    if (j % 2 === 1)
      for (const s of both) g.tower(0x745241, x, 0.085, s * (width * 0.5 - 0.197), 0.022, 0.025, 0.014, 5)
  }
  for (const s of both) {
    const n = Math.ceil(length / 2.63)
    for (let i = 0; i <= n; i++) {
      const q = g.at(-length * 0.5 + (i * length) / n, 0, width * s * 0.49)
      q.tower(0x7b4b34, 0, -0.118, 0, 0.118, 0.157, 1.74, 9, WOOD)
      q.tower(0xe9d8af, 0, 0.784, 0, 0.127, 0.142, 0.137, 9)
      for (let k = 0; k < 3; k++) q.tower(0xd3b888, 0, 0.51 + k * 0.038, 0, 0.137, 0.14, 0.035, 9)
      if (s === 1 && i === 1) lifeRing(q, 0, 0.338, 0.173, 0.366)
      if (i === n) continue
      const pt = (t) => [(t * length) / n, 0.561 - 0.211 * Math.sin(Math.PI * t), 0]
      if (i !== 1) for (let k = 0; k < 7; k++) q.beam(0xf1d3a0, pt(k / 7), pt((k + 1) / 7), 0.041)
    }
  }
}
function harbor(b) {
  // A granite quay surrounds the inlet. A visitor sees the backs of blocks
  // and the next set of streets during the overhead pass.
  b.block(0x978676, 0, -1.786, -82, 234, 4.272, 119.7, PAVE)
  b.block(0x8d8074, 0, -1.786, 84, 224, 4.272, 111.2, PAVE)
  for (const s of both) {
    b.block(0x8c8077, s * 89.991, -1.92, 1, 116, 4.541, 65, PAVE)
    b.block(0xbdb2a1, 0, 0.286, s > 0 ? 28.381 : -22.17, 78, 0.292, 0.462)
    const front = b.at(0, 0.389, s > 0 ? 28.247 : -22.116, s > 0 ? Math.PI : 0)
    for (let j = -18; j <= 18; j++) {
      const q = front.at(j * 1.716, 0, 0)
      q.block(q.pick([0x9c8a7c, 0x655f61, 0x887671]), 0, -0.581, 0.079, 1.677, 0.998, 0.149)
      if (j % 2 === 0) {
        q.block(0x654834, 0, -0.769, 0.238, 0.177, 1.691, 0.171)
        q.block(0x36475a, 0, -0.15, 0.244, 0.19, 0.164, 0.242)
        q.tower(0x36475a, 0, 0.094, -0.343, 0.146, 0.198, 0.28, 8)
        q.tower(0x36475a, 0, 0.258, -0.343, 0.212, 0.226, 0.103, 8)
      }
      if (j % 4 === 1 || j % 4 === -3) parkLamp(q, 0, 0.061, -1.034, 0.883)
      if (j % 4 === 3) lifeRing(q, 0, -0.536, 0.209, 0.354)
    }
    for (let i = -3; i <= 3; i++) {
      const x = s * 32.036,
        z = i * 7.233 + 2
      const p = b.at(x, 0.383, z, -s * HALF)
      p.block(0xada289, 0, -0.39, 0, 7.186, 0.847, 0.406)
      parkLamp(p, 0, 0, -0.47, 1.047)
      if (i % 2 === 0) bench(p, 2.997, 0, -1.147, 0.07)
      else bushes(p, -2.18, 0, -1.264, 0.697, 'lime')
    }
    street(
      b,
      [
        [s * 36, -56],
        [s * 36, 52]
      ],
      4.4,
      0.399
    )
    for (let j = -4; j <= 4; j++) {
      const t = b.at(s * (44.227 + b.r()), 0.328, j * 9.427, -s * HALF)
      tenement(t, 9.209, 6.183, 3 + ((b.r() * 4) | 0), { shop: true })
      if (j % 2 === 1) cafe(t.at(0.626, 0.161, 4.406), 2)
      if (j % 3) broadleaf(t, -4.349, 0.019, 5.193, 0.912 + b.r() * 0.48, j % 2 ? 'park' : 'birch', 1)
    }
  }
  street(
    b,
    [
      [-75, -27.12],
      [59, -27.12]
    ],
    4.628,
    0.386
  )
  street(
    b,
    [
      [-72, 32.81],
      [59, 32.81]
    ],
    4.123,
    0.407
  )
  for (let j = -4; j <= 4; j++) {
    if (j === -3) continue
    const p = b.at(j * 8.915, 0.361, 39.676, Math.PI)
    tenement(p, 8.77, 6.171, j % 3 === 1 ? 6 : 4, { c: p.pick(plaster), shop: true })
    broadleaf(b, j * 8.916 + 2.85, 0.344, 30.167, 1.195, j % 2 ? 'park' : 'lime', 1)
  }
}
function sodermalm(b) {
  const grey = 0x71666a,
    green = 0x82a83c
  b.block(grey, 0, 2.885, -75.27, 137, 5.24, 79.12, PAVE)
  b.plane(green, 0, 5.542, -61, 133, 50, GRASS)
  b.block(0x9c8364, 0, 1.329, -32.895, 116, 1.919, 5.686)
  b.plane(0xb6a78e, 0, 2.32, -32.896, 113, 5.63, PAVE)
  for (let i = -17; i < 16; i++) {
    const x = i * 2.04
    if (x < -10 || (x > 11 && x < 29) || (x > 4 && x < 9)) continue
    const r = 0.871 + b.r() * 0.391
    b.stone(b.pick([0x6e625b, 0x5b5050, 0x947964, 0x725641]), x, 1.64, -30.021, r, 1.463, r * 0.63, 7)
    bushes(b, x, 2.11, -30.613, 0.89, i % 2 ? 'lime' : 'park')
    if (i % 2 === 1) broadleaf(b, x, 2.05, -30.66, 0.71 + b.r() * 0.236, i % 3 ? 'park' : 'lime', 2)
  }
  for (let i = -18; i < 18; i++) {
    const x = i * 1.917
    b.stone(b.pick([0x66655e, 0x917c61, 0x66574d]), x, 3.67, -35.497, 1.596, 2.383, 1.041, 6)
    if (!(i % 2) && x < -5) broadleaf(b, x, 5.343, -36.621, 1.15 + b.r() * 0.531, i % 4 ? 'lime' : 'park', 1)
  }
  for (let i = 0; i < 5; i++) {
    const x = -32.21 + i * 8.264
    if (i === 1) continue
    const t = b.at(x, i <= 2 ? 0.351 : 2.317, i <= 2 ? -31.772 : -33.312, i === 2 ? -0.082 : 0.023)
    if (i <= 2) t.block(0x9d826a, 0, 0.931, 0.41, 8.246, 1.981, 5.99)
    tenement(t, 8.062, 6.218, i === 2 ? 4 : i % 2 ? 3 : i === 4 ? 2 : 4, {
      c: [0xe3994b, 0xffc457, 0xc9694a, 0xe8975f, 0xffba61][i],
      detail: 2,
      shop: i < 3,
      hStep: 1.54
    })
    if (i < 3) awning(t, 0, 2.418, 3.331, 4.287, 0xf05229, 0.861)
  }
  for (let j = 0; j < 5; j++) {
    if (j === 1 || j === 4) continue
    const q = b.at(-31.1 + j * 8.933, 5.541, -42.716 + b.r(), 0.028)
    tenement(q, 8.662, 7.415, 3 + (j % 3 === 0 ? 1 : 0), { c: q.pick(plaster), detail: 1 })
  }
  street(
    b,
    [
      [-44, -49],
      [45, -49]
    ],
    3.058,
    5.588
  )
  for (let i = -6; i <= 6; i++) {
    if (i === 1 || i === 2) continue
    const x = i * 8.38,
      z = -57.384 - b.r() * 2.469
    tenement(b.at(x, 5.598, z, 0.149), 8.066, 8.362, 3 + ((b.r() * 3) | 0), { c: b.pick(plaster), detail: 0 })
  }
  katarina(b.at(14.341, 5.578, -43.564, 0.332, 0.49))
  for (let i = 0; i < 14; i++) {
    const x = 6.04 + i * 1.828
    broadleaf(
      b,
      x,
      5.521,
      -38.596 - b.r() * 4.37,
      (x < 17 ? 0.37 : 0.973) + 0.197 * b.r(),
      b.pick(['park', 'lime', 'royal', 'birch']),
      1
    )
    bushes(b, x, 5.456, -37.614, 0.875)
  }
  tenement(b.at(22.187, 5.549, -41.266), 7.88, 6.75, 4, { detail: 2, c: 0xf09356 })
  // Supporting arches of the quay and the covered Metro approach.
  for (const side of both) {
    const gate = b.at(-25.35, 0.35, side < 0 ? -30.24 : 36.124, side > 0 ? Math.PI : 0)
    gate.block(0x866850, 0, 5.153, -2.101, 7.065, 1.449, 5.175)
    gate.block(0x292e43, 0, 2.281, -4.321, 5.672, 4.42, 0.15)
    for (const s of both) {
      gate.block(0x987452, s * 2.825, 2.471, -1.953, 1.08, 4.976, 4.728)
      gate.block(0xffe0a9, s * 2.822, 4.452, 0.412, 1.207, 0.21, 0.23)
      bushes(gate, s * 2.33, 5.879, -1.982, 1.026, 'park')
    }
    gate.block(0xc29765, 0, 5.931, -1.934, 7.21, 0.217, 5.142)
    gate.block(0x36384b, 0, 1.031, 1.808, 3.23, 0.321, 5.347)
    for (const k of both) gate.block(0x9a9493, k * 0.726, 1.193, 1.835, 0.087, 0.085, 5.551)
  }
  for (let i = 0; i < 13; i++) {
    const g = b.at(8.412 + i * 1.824, 0, -29.997)
    archlight(g, 0, 0.352, 0, 0.668, 0.786, 0x182c38, 0xc0ae83)
    for (const s of both) g.block(0x6e5750, s * 0.362, 1.02, 0.11, 0.041, 1.21, 0.048)
    if (i % 3 === 2) bushes(g, 0, 2.286, -0.541, 0.583, 'lime')
  }
  // The pedestrian stair at the foot of the cliff climbs to the terrace.
  for (let k = 0; k < 12; k++)
    b.block(0xcfb999, 6.69, 0.451 + k * 0.164, -28.872 - k * 0.119, 2.42, 0.177, 0.165)
  for (let k = 0; k < 19; k++) {
    b.block(0xd0c3ab, 6.7, 2.459 + k * 0.167, -30.535 - k * 0.349, 2.42, 0.185, 0.371)
    if (k % 2 === 0)
      for (const s of both)
        b.block(0x233748, 6.7 + s * 1.11, 2.831 + k * 0.167, -30.53 - k * 0.349, 0.059, 0.674, 0.061)
  }
  for (const s of both)
    b.beam(0x253854, [6.7 + s * 1.11, 3.169, -30.476], [6.7 + s * 1.11, 6.244, -36.887], 0.069)
  for (let k = 0; k < 10; k++) b.block(0xddd5ba, 6.69, 0.463, -29.119 + k * 0.459, 1.721, 0.026, 0.215)
  for (const x of [-2.338, 12.7, 17.56]) parkLamp(b, x, 2.308, -30.9, 1.171)
  fence(b, [-10, 2.324, -30.19], [5.51, 2.324, -30.19])
  fence(b, [8, 2.324, -30.19], [27.08, 2.324, -30.19])
}
function metro(b, root, animate) {
  // Open-sided bridge with stone piers, running rail and sleepers.
  const g = b.at(-25.35, 0, 2.454, HALF)
  const navy = 0x214457,
    metal = 0x8b999e
  g.block(navy, 0, 1.221, 0, 54, 0.537, 3.421)
  for (const s of both) {
    g.block(metal, 0, 1.533, s * 0.727, 54, 0.102, 0.094)
    g.block(0xe6be7a, 0, 1.612, s * 1.716, 54, 0.198, 0.113)
    fence(g, [-26.71, 1.673, s * 1.686], [26.71, 1.673, s * 1.686], 0.673, navy, 0.054, 1.671)
  }
  for (let j = 0; j < 97; j++) g.block(0x645242, j * 0.555 - 26.666, 1.5, 0, 0.202, 0.085, 2.034)
  for (let j = -3; j <= 3; j++) {
    const t = g.at(j * 7.542, 0, 0)
    t.block(0x94827b, 0, 0.058, 0, 1.78, 2.128, 3.27, PAVE)
    t.block(0xc0ae90, 0, 0.892, 0, 2.576, 0.301, 3.356)
    t.block(0x58595a, 0, -0.227, 0, 2.378, 0.521, 3.61, PAVE)
    for (const s of both) t.beam(navy, [s * 0.92, -0.027, 0], [s * 3.051, 1.177, 0], 0.248, 2.756)
  }
  drive(b, root, animate, [-25.35, 43], [-25.35, -37], 5.47, 0x1578c3, 'train', 0.638, 0.664, 1.573)
  const p = b.at(-15.617, 0.39, -22.781, 0.178)
  p.tower(0x24384a, 0, 1.691, 0, 0.062, 0.122, 3.516, 9)
  p.block(0x21619a, 0, 2.644, 0, 3.49, 0.765, 0.196)
  p.sign('Slussen', 0, 2.644, 0.133, 3.146, 0.713)
  p.round(0xfcf5de, 0, 3.961, 0, 0.929, 0.931, 0.187, 18, 12)
  p.sign('T', 0, 3.929, 0.201, 1.316, 1.76, '#154899', null, 900, 0.98)
  p.arch(0x1264ab, 0, 3.961, 0.166, 0.886, 0.127, 0.087, 24)
}
export function slussen(b, root, animate) {
  harbor(b)
  sodermalm(b)
  gondolen(b, root, animate)
  metro(b, root, animate)
  for (let i = 0; i < 4; i++) {
    drive(
      b,
      root,
      animate,
      [-79, -26.081],
      [69, -26.081],
      i === 1 ? 5.083 : 5.61 + i * 0.25,
      [0xe45532, 0xcf3836, 0x387abe, 0xecc224][i],
      i === 1 ? 'bus' : 'car',
      0.716,
      [0.14, 0.431, 0.743, 0.351][i],
      0.446
    )
    drive(
      b,
      root,
      animate,
      [86, 31.87],
      [-84, 31.87],
      6.573,
      [0xffd649, 0xdc5722, 0x2576a7, 0xf65b53][i],
      i === 2 ? 'bus' : 'car',
      0.79,
      i * 0.266,
      0.457
    )
  }
  cycleRack(b, 8.931, 0.38, -23.872, 6, 0.228, 0.746)
  for (const x of [-13.243, -2.882, 3.16, 17.294]) bench(b, x, 0.391, -23.684, 0, 0.938)
  cafe(b.at(-7.845, 0.41, -23.981), 3, 0xe7692b)
  cafe(b.at(24.166, 0.415, -23.744), 2, 0x15467d)
  // Floating moorings and a lower promenade on the opposite shore.
  timberDock(b.at(-16.151, -0.104, -20.486), 11, 2.416)
  timberDock(b.at(14.794, -0.104, -20.486), 12.371, 2.415)
  timberDock(b.at(-13.84, -0.248, 3.266, 0.58), 6.93, 1.818)
  timberDock(b.at(14.121, -0.248, 2.162, -0.42), 7.968, 1.958)
  for (const s of both) {
    for (let i = 0; i < 8; i++) {
      const q = b.at(s * (8.822 + 0.374 * Math.sin(i * 1.128)), -0.527, -5.87 + i * 1.843)
      q.turn(
        i === 3 ? 0xffdb3c : 0xfe542a,
        0,
        0,
        0,
        [
          [-0.211, 0.082],
          [-0.06, 0.181],
          [0.13, 0.147],
          [0.214, 0.085],
          [0.214, 0]
        ],
        9
      )
      q.tower(0xfff8d5, 0, 0.068, 0, 0.17, 0.182, 0.069, 9)
    }
    const d = b.at(30.1 * s, -0.119, 9.161, HALF)
    timberDock(d, 18.87, 2.041)
  }
  // Promenade visitors and the queues at the two landings.
  for (const s of both) {
    for (let j = 0; j < 4; j++)
      visitor(
        b,
        s * (12.114 + j * 1.236),
        -0.018,
        -20.425 + 0.167 * (j % 2),
        -s * 0.386,
        j,
        undefined,
        0.885,
        { wave: j === 2, cap: j % 2 ? 0x243f58 : 0 }
      )
    visitor(b, 30.2 * s, -0.026, 7.785, -s * HALF, 2, 0xf16e2e, 0.859, { cap: 0xfbb342 })
    friend(b.at(s > 0 ? 17.194 : -13.243, 0.748, -23.629, -s * 0.1, 0.824), {
      kind: s < 0 ? 0 : 1,
      sit: true
    })
    pedestrian(
      b,
      root,
      animate,
      [
        [s * 33.199, -16.808],
        [s * 33.114, 2.392],
        [s * 33.146, 23.884]
      ],
      0.401,
      { kind: s > 0 ? 1 : 3, coat: s > 0 ? 0xf53832 : 0x177453, scale: 1.048, phase: s > 0 ? 0.35 : 1.39 }
    )
  }
  for (const [x, z, i, a] of [
    [-19.6, -23.76, 2, 0.374],
    [-18.611, -23.993, 0, -0.349],
    [7.631, -23.032, 1, 2.651],
    [21.858, -24.026, 2, -0.735],
    [20.671, -23.653, 1, 1.717],
    [-3.414, -22.938, 3, 1.433],
    [0.717, -24.473, 0, -0.124]
  ]) {
    visitor(b, x, 0.406, z, a, i, undefined, 1.06, { pack: i === 1 })
  }
  pedestrian(
    b,
    root,
    animate,
    [
      [-20.614, -22.576],
      [-9.671, -22.496],
      [10.743, -22.527],
      [21.466, -22.689]
    ],
    0.463,
    { kind: 0, cap: 0x1484ac }
  )
  pedestrian(
    b,
    root,
    animate,
    [
      [-9.768, -31.249],
      [-0.214, -31.637],
      [4.856, -31.472]
    ],
    2.365,
    { kind: 2, coat: 0xea543a, phase: 0.526 }
  )
  // Small sailing school. Each floating jetty has a slatted locker and a pennant.
  for (const s of both) {
    const mooring = b.at(s < 0 ? -13.84 : 14.121, -0.162, s < 0 ? 3.266 : 2.162, s < 0 ? 0.58 : -0.42)
    visitor(mooring, 1.363, 0, 0.023, -s * HALF, 0, 0xe28122, 0.826, { cap: 0x3674ae })
    mooring.block(0x835837, -1.814, 0.253, 0, 1.432, 0.548, 0.93, WOOD)
    mooring.block(0xffe4bb, -1.814, 0.567, 0, 1.527, 0.118, 0.994, WOOD)
    mooring.tower(0x502d2a, -0.733, 0.973, -0.412, 0.032, 0.056, 1.974, 8)
    mooring.tri(
      s > 0 ? 0xe34d2e : 0x15a88d,
      [-0.723, 1.353, -0.412],
      [-0.723, 1.941, -0.412],
      [0.114, 1.741, -0.288]
    )
    lifeRing(mooring, -1.641, 0.43, 0.491, 0.283)
  }
  suburbs(b, { dist: 64, y: 0.373, harbor: true })
}
