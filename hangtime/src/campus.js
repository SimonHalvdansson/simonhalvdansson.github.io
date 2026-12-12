// A compressed walk around Sjön Sjön. North points towards negative Z.
// Courtyard layout informed by the LTH campus plan, site photographs and
// a visual study from above the lake. All construction is original.
import { railway } from './sparvag.js'
import { science } from './vattenhallen.js'
import { visitor, friend, cyclist, pedestrian } from './crowd.js'
import { T, TAU } from './kit.js'
import { GLOW, BRICK, GRASS, PAVE, WOOD, GLASS, LEAF, SLATE, both, HALF } from './model.js'
import {
  lawn,
  bank,
  bounds,
  outline,
  street,
  path,
  bench,
  parkLamp,
  broadleaf,
  bushes,
  reeds,
  fence
} from './gardens.js'
import { campusBlock, glassHall, panels, ventilate, suburbs } from './architecture.js'
import { cycleRack, drive, car, paint, moving } from './traffic.js'
const red = 0xb75e42,
  roof = 0x465268,
  copper = 0x8bbeac,
  green = 0x8dbc4e
function researchHall(b, x, z, m, vHouse = false) {
  const p = b.at(x, 0, z, -HALF),
    w = m ? 30 : 28
  const h = campusBlock(p, w, 6.42, 5, { pitch: 0.964, cap: copper, c: red, detail: 2, blind: true })
  for (const j of both) {
    const v = p.at(0, 0, 0, j * HALF)
    v.block(0x764438, 0, h * 0.46, w / 2 + 0.021, 0.92, h * 0.92, 0.174)
    for (let k = 0; k < 5; k++) v.pane(0x466988, 0, 1.21 + 1.655 * k, w / 2 + 0.119, 0.655, 0.92, GLASS)
    v.sign(vHouse ? 'V' : m ? 'M' : 'E', 1.726, h - 1.44, w / 2 + 0.062, 1.65, 2.05, '#fff3cb')
    const t = p.at(j * w * 0.225, h + 0.26, 0)
    t.block(0x42626a, 0, 0.45, 0, 1.7, 1.073, 3.4)
    t.block(copper, 0, 1.06, 0, 1.86, 0.14, 3.6)
    t.block(0x224355, 0, 0.771, 1.72, 1.487, 0.341, 0.035, GLASS)
  }
  const wing = p.at(0, 0, 5.44)
  campusBlock(wing, w * 0.549, 4.51, 3, { c: red, entry: true })
  wing.block(0x2c333d, 0, 3.141, 2.299, 6.88, 1.067, 0.127)
  wing.sign(vHouse ? 'V-HUSET' : m ? 'M-HUSET' : 'E-HUSET', 0, 3.141, 2.397, 6.54, 0.98)
  for (const j of both) campusBlock(p.at(j * w * 0.372, 0, 4.39), 3.7, 2.82, 1, { c: red, ribbon: true })
  cycleRack(p, -5.6, 0, 8.93, 6, 0, 0.79)
  cycleRack(p, 5.6, 0, 8.93, 6, 0, 0.79)
  // Interlocking lab spine and raised, glazed north lights.
  for (let i = 0; i < 4; i++) {
    const g = p.at((i - 1.5) * 6.54, 0, -9)
    campusBlock(g, 4.64, 13.79, 1, { c: 0xb26b50, detail: 0 })
    for (let k = 0; k < 4; k++) {
      const t = g.at(0, 2.214, k * 3.367 - 5)
      t.block(0x415463, 0, 0.43, -0.29, 3.97, 0.85, 1.741)
      t.pane(0x8ce2e7, 0, 0.42, 0.599, 3.92, 0.617, GLASS)
      t.quad(
        0xa4b3c8,
        [-2.046, 0.872, 0.66],
        [2.046, 0.872, 0.66],
        [2.046, 0.071, -1.93],
        [-2.046, 0.071, -1.93],
        SLATE
      )
    }
  }
  campusBlock(p.at(0, 0, -16), w + 1, 4.12, 3, { c: 0xa04f3b, detail: 0 })
  ventilate(p, 0, 5.544, -16, 8)
  glassHall(p, -2, 0, -19, 7.72, 3.198, 2.277)
  if (m)
    for (let i = 0; i < 3; i++) {
      const g = p.at(-6.87 + i * 6.924, 0, -24.17)
      campusBlock(g, 6.91, 12.74, 1, { detail: 0, cap: roof })
      for (const j of both)
        g.quad(
          0x697583,
          [j * 3.54, 2.159, -6.5],
          [j * 3.54, 2.159, 6.5],
          [j * 0.622, 3.64, 6.5],
          [j * 0.622, 3.64, -6.5],
          SLATE
        )
      g.block(0x4688aa, 0, 2.986, 0, 1.285, 1.277, 12.9, GLASS)
      g.block(0xdee6e6, 0, 3.686, 0, 1.58, 0.122, 13.095)
    }
}
function math(b) {
  const m = b.at(-32.73, 0, -2.18, HALF)
  const h = campusBlock(m, 35, 5.41, 5, { entry: true, detail: 2, c: 0xad583f })
  campusBlock(m.at(0, 0, -3.82), 19.67, 3.22, 3, { c: 0x9f513a })
  for (const i of both) {
    const p = m.at(i * 8.1, 0, 4.81)
    campusBlock(p, 6.115, 4.474, 2, { c: 0xb65b3d, ribbon: true })
    const t = m.at(i * 8.11, h, 0)
    t.block(red, 0, 0.723, 0, 4.82, 1.471, 4.086, BRICK)
    t.block(roof, 0, 1.54, 0, 5, 0.17, 4.32)
    ventilate(t, -0.438, 1.591, 0.285, 4)
    cycleRack(m, i * 3.45, 0.041, 4.22, 6, 0, 0.881)
  }
  m.block(0x293f56, 0, 3.21, 2.863, 6.412, 1.168, 0.197)
  m.sign('Hilbert Café', 0, 3.18, 2.992, 6.277, 1.125, '#ffbd45')
  const end = m.at(0, 0, 0, -HALF)
  end.sign('MH', 0, 7.551, 17.561, 3.82, 1.829, '#fff2d6')
  const hall = b.at(-14.97, 0.003, -25.04, 0.08)
  const e = campusBlock(hall, 17.27, 11.11, 2, { ribbon: true, entry: true, cap: 0x424b5a })
  campusBlock(hall.at(5.54, 0, -2.68), 10.593, 10.456, 2, { detail: 0 })
  for (let i = -2; i <= 2; i++) {
    const bench = hall.at(i * 3.688, e + 0.066, 0)
    bench.block(0x40556e, 0, 0.59, 0, 2.944, 1.2, 10.44)
    for (const s of both) bench.at(0, 0, 0, s * HALF).pane(0x64acb9, 0, 0.637, 1.48, 10.35, 0.794, GLASS)
    panels(bench, 0, 1.204, 0, 3, 16, 0.784)
  }
  hall.block(0x0b516c, 0, 3.141, 5.63, 7.44, 1.159, 0.213)
  hall.sign('ANNEXET', 0, 3.14, 5.775, 7.027, 1.15, '#feefbd')
  for (const i of both) {
    hall.block(0x754e35, i * 5.485, 0.237, 6.65, 4.181, 0.52, 1.196, WOOD)
    for (let j = 0; j < 7; j++) bushes(hall, i * 5.485 + j * 0.55 - 1.65, 0.54, 6.65, 0.384, 'park', 4)
  }
  campusBlock(b.at(-34.73, 0, -24.89), 10.98, 8.82, 2, { ribbon: true })
  // Märkesbacken: a row of painted section roundels in the paving.
  const order = [0xff8320, 0x1865be, 0x19bdb0, 0xffed39, 0xb03159, 0xff83b6, 0x5246ab, 0xa5c64e]
  const marks = [
    [-21.6, -14],
    [-24, -9],
    [-24, -2],
    [-21, 6],
    [-18.72, 12],
    [-18.12, 18],
    [-23, 24]
  ]
  path(b, marks, 3.05, 0.059, 0xb5aca2)
  path(
    b,
    [
      [-30, -2],
      [-24, -2]
    ],
    5.95,
    0.073
  )
  for (let k = 0; k < 8; k++) {
    const x = -24 + k * 0.84,
      z = -2 + k * 2.238
    b.oval(0xf5debc, x, 0.078, z, 0.89, 0.89, 16)
    b.oval(order[k], x, 0.081, z, 0.746, 0.746, 16)
    for (let j = 0; j < 6; j++) {
      const t = b.at(x, 0.086, z, j * 1.047 + k * 0.26)
      t.plane(0xffefd6, 0.358, 0, 0.056, 0.475, 0.077)
    }
  }
}
function union(b) {
  const sc = b.at(11.26, 0.007, -29.27, -0.126)
  const y = campusBlock(sc, 13.779, 10.124, 2, { entry: true, c: 0xc86a4b, ribbon: true })
  for (const s of both) panels(sc, s * 4.62, y + 0.08, 0, 5, 14, 0.688)
  glassHall(sc, 0, y, 0, 3.492, 1.111, 9.697)
  sc.sign('STUDIECENTRUM', 0, 3.131, 5.25, 8.717, 0.857, '#fff4d0', '#294361')
  cycleRack(sc, 3.89, 0.032, 7.21, 6)
  // Kårhuset. The brick auditorium stands above an offset lobby. Wrap
  // the continuous white-framed window band around its splayed corner.
  const k = b.at(-1.49, 0.008, -53.812, 0.29)
  const oak = 0xc46944,
    dark = 0x323643
  campusBlock(k, 16.1, 10.75, 3, { ribbon: true, step: 1.327, c: oak })
  const volume = k.at(1.223, 0, -0.804)
  volume.block(red, 0, 6.103, 0, 13.353, 5.783, 6.282, BRICK)
  volume.block(0x643f44, 0, 8.926, 0, 13.641, 0.196, 6.458)
  volume.block(roof, 0, 9.058, 0, 13.75, 0.111, 6.554, SLATE)
  for (const s of both) {
    const v = volume.at(0, 0, 0, s * HALF)
    for (let i = -2; i <= 2; i++) v.block(0x94432c, i * 1.43, 6.637, 6.67, 0.127, 4.401, 0.175, BRICK)
    for (const h of [5.314, 7.857]) v.block(0x8c412f, 0, h, 6.71, 6.233, 0.096, 0.071)
    k.block(0x4c4343, s * 7.846, 2.181, 5.697, 0.083, 4.365, 0.163)
  }
  // A shallow handled parapet, a skylight, flues, and roof access.
  for (let j = 0; j < 4; j++) {
    const g = volume.at(0, 0, 0, j * HALF)
    const w = j % 2 ? 6.36 : 13.462,
      d = j % 2 ? 6.711 : 3.139
    g.block(0x50515c, 0, 9.17, d, w, 0.239, 0.084)
    g.block(0x838589, 0, 9.308, d, w + 0.062, 0.061, 0.154)
  }
  const stair = volume.at(-4.74, 9.117, -1.126)
  stair.block(0x834b3b, 0, 0.505, 0, 2.79, 1.011, 2.852, BRICK)
  stair.block(0x454355, 0, 1.027, 0, 3.09, 0.113, 3.089)
  stair.block(0x3e5664, 0, 0.468, 1.428, 0.58, 0.942, 0.043)
  for (let j = -1; j <= 1; j++) {
    volume.block(0x77818c, 0.62 + j * 1.45, 9.23, 0.856, 1.248, 0.224, 2.409)
    volume.block(0x8dc9d1, 0.62 + j * 1.45, 9.371, 0.856, 1.133, 0.068, 2.245, GLASS)
  }
  ventilate(volume, 3.88, 9.124, -1.684, 4)
  k.block(0x465064, -6.333, 4.951, -1.537, 2.738, 0.876, 5.548, GLASS)
  k.block(0x354a55, -6.337, 5.418, -1.54, 2.963, 0.16, 5.845, SLATE)
  fence(k, [-7.892, 4.545, 1.794], [-7.893, 4.545, 5.6], 0.618, 0xc7c3ba, 0.038, 0.927)
  fence(k, [-7.892, 4.545, 1.794], [-5.455, 4.545, 1.794], 0.618, 0xc7c3ba, 0.036, 1.178)
  function bays(p, w, n) {
    p.block(oak, 0, 2.191, -0.525, w, 4.381, 1.051, BRICK)
    p.block(0xdfd0b8, 0, 0.349, 0.011, w, 0.689, 0.156)
    p.block(0x432e31, 0, 3.6, 0.025, w, 1.403, 0.127)
    p.block(dark, 0, 4.475, -0.36, w + 0.233, 0.171, 1.861)
    p.block(0x695454, 0, 4.339, 0.418, w + 0.18, 0.111, 0.188)
    for (let j = 0; j < n; j++) {
      const v = p.at(((j + 0.5 - n / 2) * w) / n, 0, 0.105),
        ww = w / n - 0.16
      v.block(0xf7e4c3, 0, 3.586, 0.016, ww + 0.079, 1.276, 0.132)
      v.pane(j === 3 ? 0xffbd68 : 0x466481, 0, 3.58, 0.089, ww - 0.084, 1.139, j === 3 ? GLOW : GLASS)
      v.block(0xffefd3, 0, 3.764, 0.118, ww, 0.066, 0.054)
      v.block(0xffefd3, 0.174, 3.597, 0.119, 0.066, 1.258, 0.054)
      v.block(0xe7ddd1, 0, 2.946, 0.11, ww + 0.183, 0.086, 0.241)
      v.block(0x955242, (-w / n) * 0.491, 2.138, -0.069, 0.124, 1.516, 0.128)
    }
  }
  bays(k.at(2.08, 0, 5.902), 12.157, 7)
  const side = k.at(-5.926, 0, 6.641, -0.367)
  bays(side, 4.149, 3)
  bays(k.at(-7.842, 0, 6.152, -HALF), 2.405, 2)
  for (let j = 0; j < 5; j++) {
    const x = 0.592 + 1.597 * j
    k.block(0xf2debc, x, 1.006, 5.937, 1.539, 0.766, 0.12)
    k.pane(0x405467, x, 1.01, 6.013, 1.416, 0.612, GLASS)
    k.block(0xe9ddc7, x + 0.174, 1.014, 6.033, 0.048, 0.616, 0.057)
  }
  // Glazed vestibule. The canopy struts and taper are visible from below.
  const door = k.at(-2.78, 0.018, 6.213)
  glassHall(door, 0, 0, 0.016, 3.375, 2.424, 1.38, 0x23425b, 0x302e35)
  for (const s of both) {
    door.block(0x41454f, s * 0.648, 0.987, 0.768, 1.245, 1.937, 0.066)
    door.pane(0x6495a4, s * 0.648, 1, 0.816, 1.092, 1.74, GLASS)
    door.block(0xffcf85, s * 0.179, 1, 0.891, 0.056, 0.511, 0.073)
    door.block(dark, s * 1.908, 1.259, 1.711, 0.066, 2.527, 0.07)
    door.beam(dark, [s * 1.907, 1.841, 1.713], [s * 1.907, 2.508, 0.846], 0.084)
  }
  door.block(0x323441, 0.381, 2.61, 0.757, 5.323, 0.161, 2.811)
  door.block(0x754a37, 0.387, 2.468, 1.967, 5.18, 0.219, 0.245)
  for (let j = -4; j <= 4; j++) door.block(0x463432, 0.366 + j * 0.56, 2.417, 0.975, 0.074, 0.13, 2.457)
  door.block(0xe1d8bd, 0, 0.09, 1.29, 4.842, 0.188, 2.335, PAVE)
  door.block(0xffdc7f, 0, 2.381, 2.021, 3.74, 0.056, 0.086, GLOW)
  k.block(0x44342d, 3.961, 2.007, 5.975, 6.415, 0.708, 0.218)
  k.sign('TEKNOLOGKÅREN', 3.961, 2.012, 6.108, 6.177, 0.651, '#f9dd9f')
  k.block(0x224167, 0.348, 2.041, 6.012, 0.658, 0.925, 0.195)
  k.sign('K', 0.348, 2.057, 6.124, 0.566, 0.774, '#fff3c1')
  k.sign('KÅRHUSET', 2.589, 6.688, 2.375, 8.714, 1.895, '#fff6de')
  k.plane(0xbcafa0, 0, 0.034, 8.31, 18.731, 6.227, PAVE)
  path(
    k,
    [
      [7.997, 10.213],
      [11.864, 6.669],
      [11.15, -2.246]
    ],
    2.317,
    0.072
  )
  const curve = Array.from({ length: 21 }, (_, j) => [
    Math.sin(j * 0.106) * 12,
    Math.cos(j * 0.106) * 12 - 0.82
  ])
  k.path(0xfff0d9, curve, 0.354, 0.114)
  // Offset the paved forecourt from the traffic lane. Follow its curved paving to
  // the crossing on John Ericssons väg, with bicycle parking clear of the kerb.
  path(
    b,
    [
      [1.011, -40.225],
      [1.155, -42.67],
      [0.561, -45.721]
    ],
    4.753,
    0.063,
    0xbcafa0
  )
  b.path(
    0xfff0d9,
    [
      [1.022, -40.012],
      [1.715, -43.132]
    ],
    0.333,
    0.122
  )
  b.path(
    0xd4cfbf,
    [
      [-14.287, -40.377],
      [-0.856, -40.377]
    ],
    0.159,
    0.083
  )
  b.path(
    0xd4cfbf,
    [
      [2.733, -40.377],
      [18.647, -40.377]
    ],
    0.159,
    0.083
  )
  parkLamp(k, -7.896, 0.034, 10.794, 1.053)
  parkLamp(k, 7.825, 0.034, 9.886, 0.997)
  bench(k, 9.275, 0.048, 7.444, -HALF)
  bench(k, 9.275, 0.048, 4.322, -HALF)
  const plinth = k.at(-7.075, 0.05, 8.96, -0.23)
  plinth.block(0x8e8781, 0, 0.133, 0, 1.49, 0.265, 1.066)
  plinth.beam(0xada79e, [-0.375, 0.262, 0], [-0.29, 2.51, -0.021], 0.45, 0.478)
  plinth.beam(0xbeb2a2, [-0.257, 1.312, 0], [0.707, 2.649, 0.071], 0.348, 0.479)
  plinth.beam(0xbeb2a2, [-0.257, 1.617, 0], [0.837, 0.537, -0.099], 0.339, 0.479)
  plinth.block(0xc5b49d, -0.009, 2.638, 0, 1.953, 0.366, 0.628)
  cycleRack(k, 5.101, 0.06, 8.534, 9, 0.023, 0.883)
  cycleRack(k, -5.363, 0.06, 10.212, 7, -0.056, 0.859)
  for (const j of [0, 1, 2]) {
    const p = k.at(1.407 + 1.831 * j, 0, 6.84)
    p.tower(0xc9b99c, 0, 0.258, 0, 0.364, 0.248, 0.485, 10)
    p.stone(0x91b54c, 0, 0.554, 0, 0.407, 0.419, 0.412, 7, LEAF)
  }
  const pole = k.at(8.59, 0, 7.129)
  pole.tower(0xf8f6de, 0, 3.654, 0, 0.048, 0.091, 7.336, 8)
  pole.block(0x1a57a1, -1.395, 6.18, 0, 2.789, 1.81, 0.047)
  pole.block(0xffd341, -1.395, 6.18, 0, 2.816, 0.306, 0.064)
  pole.block(0xffd341, -1.009, 6.18, 0, 0.277, 1.81, 0.082)
}
function housing(b) {
  const p = b.at(11.9, 0.02, 26.94, 0.28)
  // Fluted tower with a recessed service core and angled bays.
  p.tower(0x503a40, 0, 8.787, 0, 3.169, 3.169, 17.572, 9, BRICK)
  for (let i = 0; i < 9; i++) {
    const k = p.at(0, 0, 0, (i * TAU) / 9)
    const t = k.at(0.21, 0, 2.974, 0.184)
    t.block(i % 3 ? 0x684440 : 0x4f3439, 0, 9.236, 0.15, 2.079, 16.681, 0.78, BRICK)
    for (const s of both) {
      t.block(0x402f42, s * 0.84, 9.149, 0.621, 0.135, 16.956, 0.173)
      for (let j = 0; j < 12; j++)
        t.pane(i + j === 5 ? 0xf7b952 : 0x324765, s * 0.428, 1.786 + j * 1.339, 0.562, 0.584, 0.803, GLASS)
    }
    t.block(0x8a9aaa, 0, 17.62, 0.249, 2.278, 0.176, 0.937)
  }
  p.tower(roof, 0, 17.617, 0, 3.263, 3.263, 0.146, 9)
  ventilate(p, 0.157, 17.689, -1.21, 4)
  p.block(0x65788b, -0.904, 18.11, 0.45, 1.422, 0.878, 1.54)
  p.block(0xb9c2c5, -0.904, 18.64, 0.45, 1.624, 0.18, 1.74)
  p.block(0xa8e4ee, -0.904, 18.766, 0.45, 1.162, 0.118, 1.292, GLASS)
  p.block(0x899aaf, 0.859, 17.886, 0.612, 1.296, 0.391, 1.967)
  p.tower(0x2b394a, 0.852, 18.114, 0.293, 0.496, 0.496, 0.064, 14)
  p.block(0x4a5971, 0.852, 18.17, 0.304, 0.881, 0.071, 0.204)
  for (let i = 0; i < 9; i++)
    fence(
      p.at(0, 17.705, 0, (i * TAU) / 9),
      [-1.055, 0, 2.969],
      [1.055, 0, 2.969],
      0.48,
      0x9cacb5,
      0.038,
      0.96
    )
  p.sign('HELSINGKRONA', 0, 1.049, 3.648, 4.873, 0.506, '#fff1c3', '#28222e')
  for (let i = 0; i < 2; i++) {
    const d = b.at(-1 - i * 0.924, 0, 31.71 + 13.51 * i, HALF)
    const top = campusBlock(d, 13.62, 5.641, 6, { c: 0xf7e9ce, ribbon: true, finish: 0 })
    panels(d, -3.831, top + 0.092, 0, 4, 6, 0.86)
    ventilate(d, 4.112, top + 0.092, -0.73, 5)
    d.block(0x667481, 0, top + 0.46, 1.425, 2.442, 0.84, 1.716)
    d.block(0xb9b5be, 0, top + 0.936, 1.425, 2.626, 0.18, 1.875)
    for (let l = 0; l < 6; l++) {
      d.block(0xedeee6, 0, l * 1.66 + 0.378, 3.25, 13.64, 0.128, 0.893)
      d.block(0xd1e0e5, 0, l * 1.66 + 0.797, 3.666, 13.64, 0.682, 0.056)
      for (let k = -4; k <= 4; k++) d.pane(0x8795a6, k * 1.526, l * 1.66 + 0.797, 3.71, 0.055, 0.701)
    }
  }
  campusBlock(b.at(-17, 0, 34, -0.13), 10, 8, 4, { cap: copper, pitch: 1.18 })
}
function fountain(b) {
  const f = b.at(-1.725, -0.07, -19.17, 0.122)
  const steel = 0x454455,
    light = 0xe6e2d9
  for (const [x, z, h, r] of [
    [0, 1.33, 2.17, 1.1],
    [-1.83, 0.192, 3.56, 1.47],
    [0.96, 0.02, 5.61, 1.686],
    [2.151, -2.56, 7.512, 1.943],
    [-1.431, -2.91, 6.778, 2.018],
    [-3.451, -1.47, 4.912, 1.398],
    [0.068, -5.053, 5.011, 1.89]
  ]) {
    const g = f.at(x, 0, z)
    g.tower(light, 0, h * 0.475, 0, 0.089, 0.145, h * 1.09, 9)
    for (let k = -2; k <= 2; k++) {
      const p = k * r * 0.488
      g.block(steel, p, h, 0, 0.056, 0.106, 2 * r)
      g.block(steel, 0, h + 0.034, p, 2 * r, 0.107, 0.068)
      for (const s of both) {
        g.block(steel, p, h + 0.163, s * r, 0.037, 0.32, 0.048)
        if (k % 2 === 0) g.beam(light, [0, h - r * 0.62, 0], [p, h - 0.042, s * r], 0.04)
        if (k === 0) g.beam(light, [0, h - r * 0.62, 0], [s * r, h - 0.042, 0], 0.044)
      }
    }
    for (let i = 0; i < 4; i++) {
      const p = g.at(0, h, 0, i * HALF)
      p.block(steel, 0, 0.086, r, 2 * r + 0.09, 0.129, 0.108)
      p.block([0xff8767, 0xffcc5c, 0x5bffed, 0xff979e][i], 0, 0.144, r + 0.058, 2 * r, 0.054, 0.032, GLOW)
    }
  }
}
function shore(b, root, animate) {
  const lake = outline(
    [
      [-12.721, 17.643],
      [-14.059, 10],
      [-13.819, 1],
      [-16.208, -6],
      [-11.52, -12.74],
      [-5.384, -16.122],
      [0.19, -18.512],
      [10.16, -17.362],
      [16.236, -8.623],
      [15.552, 0.411],
      [12.34, 8.629],
      [8.702, 16.743],
      [1.05, 20.19],
      [-7.677, 19.489]
    ],
    4
  )
  const upper = outline([
    [-3, -25.08],
    [-6.25, -30.22],
    [-5.793, -35.213],
    [-2.68, -36.11],
    [0.749, -32.719],
    [2.151, -26.32],
    [0.65, -23.838]
  ])
  lawn(b, green, 0.001, bounds, [lake, upper])
  bank(b, lake, 0.001)
  bank(b, upper, 0.001)
  // Lake steps, wooden sun deck and a pair of projecting landings.
  const deck = b.at(-12.781, 0, 7.815, HALF - 0.06)
  for (let k = 0; k < 23; k++)
    deck.block(k % 3 === 0 ? 0xaa7041 : 0xc58b57, (k - 11) * 0.31, -0.038, 0, 0.291, 0.177, 3.826, WOOD)
  for (const s of both) {
    for (let i = -1; i <= 1; i++) deck.tower(0x855333, i * 3.217, -0.371, s * 1.713, 0.12, 0.137, 1.297, 8)
    bench(deck, 0.054, 0.045, s * 1.028, 0, 0.89)
  }
  const land = b.at(13.82, 0, 4.27, HALF + 0.237)
  for (let j = 0; j < 13; j++) {
    land.block(0x9ea5a7, -2.13, -0.036 * j, j * 0.352 - 1.5, 1.768, 0.186, 0.4)
    for (const i of both)
      land.block(0x374559, -2.13 + i * 0.825, 0.38 - 0.036 * j, j * 0.352 - 1.5, 0.046, 0.809, 0.054)
  }
  land.block(0x8e8b85, -2.13, -0.391, 3.24, 2.3, 0.135, 1.859, PAVE)
  fence(land, [-3.255, -0.337, 4.161], [-1.021, -0.337, 4.161], 0.813)
  for (const i of both)
    land.beam(0x353944, [-2.13 + i * 0.825, 0.792, -1.5], [-2.13 + i * 0.825, 0.339, 2.79], 0.066)
  // Small island, willow, nesting ducks and floating leaves.
  b.turn(
    0x896642,
    -4.61,
    -0.18,
    -15.18,
    [
      [-0.81, 2.02],
      [-0.077, 1.97],
      [0.055, 1.72],
      [0.14, 0, 0, green]
    ],
    17
  )
  broadleaf(b, -4.65, -0.077, -15.216, 1.042, 'willow', 2)
  for (const [x, z] of [
    [-9.36, -13.356],
    [-3.339, -15.932],
    [8.008, -16.116],
    [0.532, 19.12],
    [10.118, 10.397],
    [12.877, 1.23],
    [-10.875, 14.976],
    [-13.242, -0.635],
    [-4.463, -34.74],
    [-1.05, -25.51],
    [-4.25, 18.875],
    [7, 17.526]
  ])
    reeds(b, x, z)
  for (let k = 0; k < 93; k++) {
    const x = (k % 2 ? 9.3 : -8.861) + (b.r() - 0.5) * 2.5,
      z = (k % 2 ? -12.51 : -10.74) + (b.r() - 0.5) * 3.216,
      a = 0.08 + 0.209 * b.r()
    b.oval(b.pick([0x5b9a34, 0x6c972e, 0x8fbc42]), x, -0.571 + b.r() * 0.021, z, a, a * 0.717, 8)
    if (k % 7 === 2) b.stone(k % 3 ? 0xffafcf : 0xffefcd, x, -0.483, z, 0.098, 0.078, 0.091)
  }
  for (let k = 0; k < 4; k++) {
    moving(
      b,
      root,
      animate,
      (g) => {
        g.round(k ? 0xffc244 : 0xd9ccb0, 0, 0.117, 0, 0.435, 0.242, 0.249)
        g.round(k ? 0xffd451 : 0x1e6043, 0.241, 0.343, 0, 0.2, 0.201, 0.197)
        g.block(0xf7871b, 0.455, 0.309, 0, 0.202, 0.07, 0.136)
        for (const i of both) g.stone(0x142432, 0.33, 0.39, i * 0.164, 0.031)
      },
      (g, t) => {
        g.position.set(
          (k ? 1.665 - k * 0.65 : 2.142) + Math.sin(t * 0.471) * 2.23,
          -0.562 + 0.043 * Math.sin(t * 2 + k),
          -12.94 - k * 0.437 + 0.29 * Math.cos(t * 0.47)
        )
        g.rotation.y = Math.PI / 2 - Math.cos(t * 0.471) * 1.58
        g.scale.setScalar(k ? 0.57 : 1.1)
      }
    )
  }
}
export function campus(b, root, animate) {
  shore(b, root, animate)
  fountain(b)
  math(b)
  housing(b)
  union(b)
  researchHall(b, 31.52, -0.18, false)
  researchHall(b, 31.52, 34.72, true)
  researchHall(b, 36.21, -60.641, false, true)
  street(
    b,
    [
      [-50, -136],
      [-50, 136]
    ],
    5.31,
    0.016
  )
  street(
    b,
    [
      [-94, -37.93],
      [81, -37.93]
    ],
    4.233,
    0.032
  )
  street(
    b,
    [
      [-50, 24],
      [-21, 24],
      [-14, 23.4],
      [-7.85, 24],
      [-6.1, 25.41],
      [-6.1, 45.9],
      [-7.3, 48.3],
      [-41, 49],
      [-50, 51]
    ],
    4.3,
    0.024
  )
  path(
    b,
    [
      [-24, -10.227],
      [-20.347, -15.417],
      [-1.06, -18.976],
      [15.368, -19.537],
      [22.187, -20.9]
    ],
    1.891
  )
  path(
    b,
    [
      [19.9, -82],
      [19.9, -24],
      [18.2, -12.869],
      [18.2, 6.361],
      [18.28, 57],
      [11, 60],
      [-3, 59.61],
      [-6, 48]
    ],
    1.849
  )
  path(
    b,
    [
      [18.64, 0],
      [24.226, 0]
    ],
    1.775
  )
  path(
    b,
    [
      [-18.5, 21.4],
      [-7.3, 21.38],
      [5.342, 21.381],
      [18.12, 18.4],
      [31, 17.56],
      [65, 17.56]
    ],
    1.561
  )
  path(
    b,
    [
      [-14, 21.376],
      [-15.35, 8.336],
      [-12, 8.22]
    ],
    1.09
  )
  path(
    b,
    [
      [1.64, -18.8],
      [4.442, -23],
      [3.978, -33.886],
      [0, -37.609]
    ],
    1.464
  )
  path(
    b,
    [
      [11.26, -19.528],
      [11.26, -25.429]
    ],
    3.348
  )
  path(
    b,
    [
      [-24.53, -33.211],
      [-9.62, -33.227],
      [-7.928, -37.69]
    ],
    3.003
  )
  path(
    b,
    [
      [-24.53, -9.512],
      [-26.49, -20.337],
      [-26.308, -37.51]
    ],
    1.587
  )
  for (let k = 0; k < 11; k++) {
    const z = -15.201 + k * 3.04
    if (k !== 5) parkLamp(b, 19.726, 0.023, z, 0.744)
    if (k % 2 === 1) bench(b, 16.73, 0.016, z, -HALF, 0.873)
    if (k % 2 === 0) parkLamp(b, -17.22, 0.01, z, 1.04)
  }
  b.plane(0x908982, -32, 0.054, 18.58, 17.71, 7.46, PAVE)
  for (let j = 0; j < 9; j++) {
    b.plane(0xfbf5df, -39.868 + j * 1.856, 0.069, 17.382, 0.045, 3.585)
    if (j === 3 || j === 5 || j === 8) continue
    car(b, -38.956 + j * 1.856, 0.08, 17.246, HALF, b.pick(paint), 0.76)
  }
  // Southern housing forecourt and the route between the labs.
  b.plane(0xb5b2a6, 5.767, 0.024, 26.081, 19.322, 7.43, PAVE)
  b.plane(0xbdafa0, 7.021, 0.026, 34.294, 10.474, 9.241, PAVE)
  path(
    b,
    [
      [8.131, 28],
      [10.245, 38.116],
      [17.93, 39.443]
    ],
    1.68,
    0.045
  )
  path(
    b,
    [
      [-6.4, 35],
      [-19, 35],
      [-34, 32],
      [-42, 26],
      [-50, 26]
    ],
    1.81,
    0.032
  )
  path(
    b,
    [
      [18.256, 34.73],
      [26.425, 34.73]
    ],
    3.719
  )
  path(
    b,
    [
      [18.263, 4.743],
      [22.27, 4.743],
      [22.27, -6.49],
      [18.347, -6.49]
    ],
    2
  )
  path(
    b,
    [
      [18.662, -20.458],
      [35.61, -20.458],
      [42.03, -23.444],
      [55, -23.444]
    ],
    1.808
  )
  path(
    b,
    [
      [29.722, -20.458],
      [29.722, -27.821],
      [25.229, -32.447],
      [25.229, -38.11]
    ],
    1.522
  )
  street(
    b,
    [
      [54, -93],
      [54, 17.48],
      [72, 19],
      [77, 35],
      [77, 62]
    ],
    4.456,
    0.015
  )
  b.plane(0xaba69d, 43.445, -0.001, -30, 16.6, 8)
  b.plane(0x898581, 43.445, 0.044, -29.874, 14.61, 8.427, PAVE)
  for (let i = 0; i < 7; i++)
    if (i !== 3) car(b, 38.102 + i * 1.749, 0.085, -31.537, HALF, b.pick(paint), 0.89)
  cycleRack(b, 5.34, 0.039, 24.561, 9, 0.19, 0.932)
  cycleRack(b, 6.855, 0.031, 29.429, 10, 0.053, 0.912)
  for (let k = 0; k < 3; k++) {
    const garden = b.at(25.63, 0.025, 23.179 + k * 2.873)
    garden.block(0x745b40, 0, 0.165, 0, 6.43, 0.34, 1.29, WOOD)
    garden.plane(0x755232, 0, 0.343, 0, 6.08, 1.17)
    for (let j = 0; j < 11; j++) bushes(garden, -2.65 + j * 0.53, 0.344, 0, 0.381, j % 4 ? 'lime' : 'pink', 3)
  }
  for (let k = 0; k < 12; k++) {
    const x = -45 + k * 4.69
    if ((x > -9 && x < 2) || (x > -25 && x < -18)) continue
    broadleaf(b, x, 0.01, 20.568 + (k % 2) * 1.03, 1.05 + b.r() * 0.31, b.pick(['park', 'lime', 'pink']), 1)
    if (k % 2 === 1) bench(b, x, 0.029, 22.031, 0, 0.857)
  }
  for (let j = 0; j < 14; j++) {
    const x = 21.356 + j * 2.309
    if (j === 2) continue
    broadleaf(b, x, -0.003, -34.768 + b.r() * 0.917, 0.767 + 0.48 * b.r(), j % 3 ? 'lime' : 'pink', 1)
    if (j % 2 === 1) parkLamp(b, x, 0.031, -35.117, 0.897)
  }
  for (let j = 0; j < 8; j++) {
    const x = 23.3 + j * 3.392
    bushes(b, x, 0, -16.856, 0.941, j % 3 ? 'park' : 'pink')
    if (j % 2 === 0) broadleaf(b, x, 0.014, -16.965, 1.11 + b.r() * 0.383, j === 2 ? 'pink' : 'birch', 1)
    if (j % 3 === 0) bench(b, x, 0.001, -18.801, Math.PI)
  }
  // Handball goals by the grass practice pitch on Klas Anshelms väg.
  const pitch = b.at(25.067, 0.031, -24.31)
  pitch.plane(0x67a543, 0, 0, 0, 6.5, 6, GRASS)
  for (const s of both) {
    pitch.plane(0xe9edc9, s * 3.12, 0.012, 0, 0.077, 5.63)
    pitch.plane(0xe9edc9, 0, 0.012, s * 2.815, 6.28, 0.078)
    const g = pitch.at(0, 0.016, s * 2.81)
    g.block(0xfffaf0, 0, 1.291, 0, 2.441, 0.088, 0.081)
    for (const i of both) {
      g.block(0xfffaf0, i * 1.19, 0.646, 0, 0.08, 1.29, 0.082)
      g.beam(0xfffaf0, [i * 1.19, 1.29, 0], [i * 1.19, 0, s * 0.72], 0.063)
    }
    for (let k = -5; k <= 5; k++) g.beam(0xd8dddb, [k * 0.21, 1.29, 0], [k * 0.21, 0, s * 0.72], 0.018)
  }
  pitch.plane(0xfdf3cd, 0, 0.012, 0, 6.27, 0.062)
  // Rows of trees on Tornavägen and clustered lakeside vegetation.
  for (const s of both)
    for (let k = 0; k < 25; k++)
      if (k > 2)
        broadleaf(b, -50 + s * 5.531, 0, -55 + k * 4.517, 0.95 + b.r() * 0.332, k % 4 ? 'lime' : 'park', 0)
  for (let k = 0; k < 18; k++) {
    const x = -38.794 + k * 4.38
    const height = 0.92 + b.r() * 0.527
    if ((k >= 5 && k <= 6) || (k >= 12 && k <= 13))
      broadleaf(b, x, 0.013, -41.957, height * 0.896, k % 3 ? 'park' : 'pink', 1)
    else if (k > 0 && k <= 4) {
      const box = b.at(x, 0.051, -41.901)
      box.block(0x745c4a, 0, 0.163, 0, 3.641, 0.292, 1.211, WOOD)
      for (let j = -3; j <= 3; j++) bushes(box, j * 0.492, 0.292, 0, 0.359, j % 2 ? 'park' : 'pink', 3)
    } else if (k === 7 || k === 11 || k === 0) bushes(b, x, 0.057, -42.617, 0.692, 'park')
  }
  const canopy = [
    [-21.363, -12.74, 1.277, 'pink'],
    [-9.853, -14.456, 1.211, 'pink'],
    [6.598, -17.933, 1.198, 'pink'],
    [14.479, -13.901, 1.038, 'birch'],
    [-17.1, -4.857, 1.081, 'park'],
    [-21.224, 10.722, 1.071, 'pink'],
    [-14.074, 16.551, 1.028, 'pink'],
    [14.828, 6.882, 0.79, 'park'],
    [13.773, 13.152, 1.262, 'lime'],
    [-16.5, 2.75, 0.973, 'birch'],
    [-16.309, 13.6, 0.837, 'park'],
    [15.645, -15.234, 1.334, 'pink'],
    [2.788, -23.35, 1.024, 'park'],
    [17.027, -22.271, 0.863, 'pink'],
    [-7.88, -35.245, 1.16, 'lime']
  ]
  for (const [x, z, s, type] of canopy) broadleaf(b, x, 0, z, s, type, 2)
  for (let j = 0; j < 58; j++) {
    const a = b.r() * TAU,
      d = 42 + b.r() * 26,
      x = d * Math.cos(a),
      z = d * Math.sin(a)
    if (x < -16 && x > -41 && z < -53) continue
    if ((x < -9 && Math.abs(z + 48.72) < 5.74) || (z < -50 && x < 0 && x > -19.586)) continue
    if (
      Math.abs(z + 38) < 3 ||
      Math.abs(x + 50) < 3 ||
      Math.abs(x - 20) < 2 ||
      (x > 19 && x < 52) ||
      (Math.abs(x) < 11 && z < 0)
    )
      continue
    broadleaf(b, x, 0, z, 1.07 + b.r() * 0.86, b.pick(['park', 'birch', 'lime', 'pink']), 1)
  }
  for (let j = 0; j < 35; j++) {
    const a = j * 0.187,
      z = Math.sin(a) * 18.04,
      x = Math.cos(a) * 15.714
    if ((Math.abs(z) > 16 && x < 8 && x > -5) || (z > 0 && Math.abs(x) < 12) || (x < 0 && z > 0)) continue
    bushes(b, x, 0.006, z, 0.458 + b.r() * 0.632, j % 7 ? 'park' : 'pink')
  }
  // Fysicum courts west of Tornavägen and the old water tower.
  const f = b.at(-69, 0.016, -0.8, 0.48)
  campusBlock(f, 29, 6, 4, { pitch: 1.67, cap: 0x99452d, detail: 0 })
  for (let j = -1; j < 2; j++)
    campusBlock(f.at(j * 10, 0, 11, HALF), 17, 6, 2, { pitch: 1.35, cap: 0xae5135, detail: 0 })
  b.turn(
    red,
    -59,
    0,
    -42,
    [
      [0, 2.6],
      [0.6, 2.4],
      [14.9, 2.1],
      [15.861, 2.917],
      [18.243, 2.917],
      [18.61, 2.741],
      [19.922, 0, 0, roof]
    ],
    14,
    BRICK
  )
  for (let k = 0; k < 14; k++)
    b.at(-59, 0, -42, (k * TAU) / 14).pane(0x31475e, 0, 17.088, 2.928, 0.491, 1.653)
  for (let k = 0; k < 7; k++) {
    const x = k === 1 ? -23.261 : -33 + k * 11.1
    if (x > -14) continue
    const p = b.at(x, 0, -61, 0.103)
    const height = campusBlock(p, 8.92, 8.621, 4, { c: red, entry: true, cap: 0x53636b })
    ventilate(p, 0, height + 0.089, -1.104, 5)
    p.block(roof, -0.628, height + 0.373, 1.393, 2.243, 0.664, 1.36)
    p.block(0x83b4c8, -0.628, height + 0.729, 1.394, 2.086, 0.121, 1.157, GLASS)
    p.plane(0xbfb196, 0, 0.115, 5.211, 3.325, 2.881, PAVE)
  }
  drive(b, root, animate, [-85, -36.941], [82, -36.941], 5.2, 0xa1ce27, 'bus', 0.76, 0.422)
  drive(b, root, animate, [-51.28, -89], [-51.28, 91], 6.32, 0xef952a, 'car', 0.86)
  drive(b, root, animate, [-48.737, 78], [-48.737, -82], 7.32, 0xffe2be, 'car', 0.89, 0.54)
  campusWalks(b, root, animate)
  suburbs(b, { dist: 74, campus: true })
  railway(b, root, animate)
  science(b)
}

function campusWalks(b, root, animate) {
  const cycle = new T.CatmullRomCurve3(
    [
      [-22.99, -10.337],
      [-20.247, -15.176],
      [-8.816, -17.302],
      [-3.939, -18.399],
      [-1.932, -18.652],
      [0.681, -18.813],
      [15.32, -19.482],
      [18.043, -16.767],
      [18.312, -8.66],
      [18.24, 4.817],
      [18.195, 16.97],
      [15.446, 19.073],
      [5.107, 21.409],
      [-11.611, 21.381],
      [-16.693, 20.464],
      [-18.358, 16.557],
      [-18.894, 12.171],
      [-21.022, 5.978],
      [-24.017, -2],
      [-23.917, -8.29]
    ].map(([x, z]) => new T.Vector3(x, 0.109, z)),
    true,
    'centripetal'
  )
  cyclist(b, root, animate, cycle, 0.026, 0.079, 0xf36b22, 0, 0.777)
  cyclist(b, root, animate, cycle, 0.026, 0.542, 0x862649, 1, 0.829)
  // Lecture breaks outside the café and the E-building.
  pedestrian(
    b,
    root,
    animate,
    [
      [-29.732, -2.55],
      [-23.68, -2.55],
      [-23.53, -9.119],
      [-23.748, -11.166],
      [-20.69, -14.941]
    ],
    0.095,
    { kind: 2, coat: 0xf57226, pack: true, phase: 0.136 }
  )
  pedestrian(
    b,
    root,
    animate,
    [
      [18.848, -14],
      [19.188, -7.24],
      [19.112, 4],
      [18.916, 12.523],
      [18.9, 17.974],
      [27.53, 17.807]
    ],
    0.082,
    { kind: 3, coat: 0x982437, pack: true, phase: 0.576 }
  )
  pedestrian(
    b,
    root,
    animate,
    [
      [-12.6, 21.816],
      [-3.29, 21.806],
      [5.397, 21.741],
      [16, 19.379]
    ],
    0.057,
    { kind: 1, coat: 0x217198, phase: 1.127 }
  )
  for (const [x, z, angle, kind, coat] of [
    [-26.916, -1.469, 1.138, 0, 0xff842a],
    [-25.361, -1.493, -1.667, 1, 0xf87621],
    [-25.283, -0.54, 2.636, 2, 0x1c6c8e],
    [22.096, 0.628, -2.721, 2, 0x9d1945],
    [21.391, -0.472, 0.341, 1, 0x8f2953],
    [22.243, -0.39, -0.586, 3, 0xd89925],
    [8.017, 25.722, 1.817, 0, 0x315676],
    [9.473, 25.593, -1.441, 3, 0x387125],
    [18.977, 33.929, 1.721, 2, 0x963d5a],
    [-13.427, -18.41, 0.012, 1, 0xf6ba2e],
    [-16.209, 7.936, HALF, 3, 0x24478a],
    [12.497, -23.291, -0.531, 2, 0x448ea1],
    [-1.656, -45.081, 1.263, 0, 0x9235a8],
    [-0.49, -45.251, -1.036, 3, 0x529a50]
  ])
    visitor(b, x, 0.065, z, angle, kind, coat, 0.889, { pack: kind % 2 === 1, wave: kind === 0 })
  const dock = b.at(-12.781, 0, 7.815, HALF - 0.06)
  for (const i of both)
    friend(dock.at(0.574 * i, 0.392, 1.117, i * 0.12, 0.752), {
      kind: i > 0 ? 0 : 2,
      sit: true,
      coat: i > 0 ? 0xfb7322 : 0x8a2945
    })
  for (const k of [1, 3, 7, 9])
    friend(b.at(16.61, 0.362, -15.201 + k * 3.04, -HALF, 0.781), {
      kind: k % 4,
      coat: k < 6 ? 0x831f54 : 0x167e8d,
      sit: true
    })
  // Outdoor tables and a long orange canopy along the Hilbert Café steps.
  const cafe = b.at(-26.856, 0.072, 1.044, HALF)
  cafe.plane(0xaca096, -0.312, 0, 0.195, 3.603, 3.171, PAVE)
  for (const j of both) {
    const table = cafe.at(j * 0.83, 0, 0.421)
    table.tower(0x394656, 0, 0.319, 0, 0.048, 0.074, 0.649, 8)
    table.tower(0xd49553, 0, 0.648, 0, 0.619, 0.625, 0.088, 12, WOOD)
    table.tower(0xf6f0ce, 0.163, 0.782, 0.072, 0.079, 0.063, 0.17, 8)
    table.tower(0x6c3932, 0.163, 0.869, 0.072, 0.067, 0.066, 0.009, 8)
    for (const i of both) {
      table.tower(0x294758, 0, 0.181, i * 0.914, 0.104, 0.126, 0.378, 6)
      table.tower(0xcf7337, 0, 0.395, i * 0.914, 0.241, 0.239, 0.079, 9)
      if (i < 0) friend(table.at(0, 0.268, i * 0.912, 0, 0.764), { kind: j + 1, sit: true, coat: 0xd55523 })
    }
  }
  const umbrella = cafe.at(0, 0.01, 0.41)
  umbrella.tower(0xbfc4b9, 0, 1.306, 0, 0.039, 0.048, 2.591, 8)
  const tip = (a) => [1.369 * Math.sin(a), 2.156, 1.369 * Math.cos(a)]
  for (let i = 0; i < 12; i++) {
    const a = tip((i * TAU) / 12),
      d = tip(((i + 1) * TAU) / 12),
      c = i % 2 ? 0xff7426 : 0xffe8b6
    umbrella.tri(c, a, d, [0, 2.576, 0])
    umbrella.quad(c, [a[0], 1.977, a[2]], [d[0], 1.977, d[2]], d, a)
  }
  // Curb cuts lead to the two parking courts and back to Tornavägen.
  path(
    b,
    [
      [-49, 10],
      [-41.41, 10],
      [-41.41, 21],
      [-38.05, 21]
    ],
    2.127,
    0.083
  )
  path(
    b,
    [
      [-49, -34.18],
      [-44.71, -34.18],
      [-39.176, -32.611],
      [-25.132, -32.611]
    ],
    2.315,
    0.052
  )
  path(
    b,
    [
      [-37.631, -27],
      [-41.694, -27],
      [-41.694, -1.542],
      [-37.331, -1.542]
    ],
    1.94,
    0.062
  )
  path(
    b,
    [
      [42.666, -26.109],
      [42.64, -23.43],
      [42.667, -20.436]
    ],
    2.235,
    0.072
  )
  path(
    b,
    [
      [26.434, -32.435],
      [34.087, -32.413],
      [41.24, -32.387]
    ],
    1.481,
    0.082
  )
  for (const [x, z, a] of [
    [-50, 24, 0],
    [-50, 9, 0],
    [-50, -34, 0],
    [1.011, -37.93, HALF],
    [25.12, -37.93, HALF],
    [54, -23.371, 0]
  ]) {
    const cross = b.at(x, 0.1, z, a)
    for (let i = -3; i <= 3; i++) cross.plane(0xf9eedb, 0, 0, i * 0.46, 3.916, 0.251)
  }
}
