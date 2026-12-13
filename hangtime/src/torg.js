import { visitor, pedestrian } from './crowd.js'
import { TAU } from './kit.js'
import { GLOW, PAVE, WATER, HALF, both } from './model.js'
import { campusBlock, glassHall, suburbs } from './architecture.js'
import { tenement, mansard, windowBay } from './stad.js'
import { street, parkLamp, broadleaf, bushes, fence } from './gardens.js'
import { cycleRack, drive, car, paint } from './traffic.js'
const stone = 0xe3b581,
  copper = 0x47867b,
  brass = 0xe0a744,
  cream = 0xffebbd,
  dark = 0x0d3737,
  sand = 0xc79772
const level = -10.816
function colonnade(g, w, y, height, n) {
  for (let k = 0; k < n; k++) {
    const t = g.at(((k + 0.5 - n / 2) * w) / n, y, 0)
    t.turn(
      cream,
      0,
      0,
      0,
      [
        [0, 0.37],
        [0.29, 0.37],
        [0.42, 0.267],
        [height - 0.582, 0.207],
        [height - 0.414, 0.332],
        [height - 0.263, 0.264],
        [height - 0.147, 0.362],
        [height, 0.372]
      ],
      10
    )
    t.block(stone, 0, height - 0.074, 0, 0.87, 0.169, 0.835)
    t.tower(0xffbe6c, 0, 0.119, 0.195, 0.227, 0.218, 0.06, 8, GLOW)
    if (k < n - 1)
      windowBay(t, (w / n) * 0.5, height * 0.46, -0.487, (w / n) * 0.517, height * 0.699, true, 1, 0xc19e73)
  }
  g.block(stone, 0, y + height + 0.136, -0.145, w + 0.403, 0.414, 1.12)
  g.block(cream, 0, y + height + 0.419, -0.191, w + 0.632, 0.185, 1.362)
  g.block(0xfdc369, 0, y + height + 0.306, 0.49, w + 0.51, 0.065, 0.115, GLOW)
}
function portico(p, w, h) {
  p.tri(stone, [-w / 2, h, 0.08], [w / 2, h, 0.08], [0, h + w * 0.187, 0.08])
  for (const s of both) {
    p.beam(cream, [0, h + w * 0.187, 0.183], [w * 0.53 * s, h - 0.035, 0.183], 0.182, 0.553)
    p.beam(0xf9a445, [0, h + w * 0.187 - 0.084, 0.326], [w * 0.508 * s, h - 0.109, 0.326], 0.047, 0.081, GLOW)
  }
  p.round(brass, 0, h + 0.705, 0.226, 0.56, 0.656, 0.188, 10)
  for (let i = -2; i <= 2; i++) p.tower(cream, 0 + i * 1.75, h - 0.28, 0.175, 0.101, 0.101, 0.479, 6)
}
function opera(p) {
  const h = campusBlock(p, 26.36, 17.413, 5, { c: 0xc0895b, step: 1.981, finish: 0 })
  mansard(p, 26.55, 17.62, h, copper, 3.519, false, true)
  for (const i of both) {
    const g = p.at(i * 9.65, 0, 7.15)
    const y = campusBlock(g, 6.23, 5.7, 5, { step: 1.91, finish: 0, c: stone })
    mansard(g, 6.454, 5.77, y, 0x283e48, 1.91, true, true)
    for (let j = 0; j < 3; j++) {
      const t = g.at(j * 1.78 - 1.78, 0, 2.9)
      t.block(0xd59454, 0, 2.18, 0, 1.306, 4.381, 0.36, GLOW)
      t.block(dark, 0, 2.16, 0.156, 1.14, 4.064, 0.178)
      t.pane(0xffc16e, 0, 3.251, 0.25, 0.934, 1.79, GLOW)
    }
    g.block(cream, 0, 4.281, 2.841, 6.32, 0.44, 0.692)
    g.block(0xfdda84, 0, 4.337, 3.237, 6.12, 0.11, 0.059, GLOW)
  }
  const wing = p.at(0, 0, 8.921)
  wing.block(0xad7957, 0, 4.878, 0.505, 12.374, 9.76, 3.012)
  colonnade(wing.at(0, 0, 2.337), 11.41, 0.54, 3.889, 6)
  colonnade(wing.at(0, 0, 2.265), 11.497, 4.95, 4.76, 6)
  wing.block(0x663934, 0, 9.287, 2.505, 10.657, 1.134, 0.133)
  wing.sign('K U N G L .   O P E R A N', 0, 9.284, 2.601, 10.07, 1.081, '#ffdd80')
  portico(wing.at(0, 0, 2.61), 12.343, 10.31)
  for (let j = 0; j < 5; j++)
    wing.block(stone, 0, j * 0.125, 3.331 - j * 0.34, 12.16 - j * 0.134, 0.12, 1.532, PAVE)
  // Raised fly tower behind the copper roof.
  p.block(0xc9b197, 0, 14.004, -1.115, 10.918, 7.012, 8.441)
  p.block(0xffc777, 0, 17.514, -1.113, 11.651, 0.149, 9.3, GLOW)
  mansard(p, 11.64, 9.25, 17.617, 0x33475c, 1.511, false, true)
  for (const i of both) {
    const v = p.at(i * 8.21, 12.153, -2.886)
    v.turn(
      copper,
      0,
      0,
      0,
      [
        [0, 2.691],
        [1.68, 2.413],
        [2.39, 2.219],
        [3.486, 1.667],
        [4.22, 0.53],
        [4.517, 0]
      ],
      12
    )
    v.tower(brass, 0, 4.743, 0, 0.069, 0.096, 0.943, 8, GLOW)
    v.round(brass, 0, 5.278, 0, 0.211, 0.256, 0.203, 8, 4, GLOW)
  }
}
function palace(p, w, d, hue, tall = 6) {
  const h = campusBlock(p, w, d, tall, { c: hue, step: 2.03, cap: 0x34494a, detail: 0, finish: 0 })
  mansard(p, w, d, h + 0.071, copper, 1.541, true, true)
  for (const side of both) {
    for (const k of both) {
      const wing = p.at(side * (w * 0.5 - 3.15), 0, k * d * 0.5, k === 1 ? 0 : Math.PI)
      wing.block(hue, 0, h * 0.5, 0, 6.328, h, 2.852)
      for (let j = 0; j < tall; j++)
        for (let i = -1; i <= 1; i++)
          windowBay(wing, 1.804 * i, 1.35 + j * 2.03, 1.471, 0.912, 1.3, i === 0 || j % 2 === 0, 1)
      wing.block(cream, 0, h - 0.209, 0, 6.516, 0.491, 3.079)
      mansard(wing, 6.562, 4.01, h, copper, 1.697, false, true)
    }
    const t = p.at(0, 0, side * d * 0.5, side > 0 ? 0 : Math.PI)
    t.block(hue, 0, h * 0.502, 0.665, 12.532, h, 1.832)
    t.block(0x77564f, 0, 2.24, 1.367, 11.897, 4.481, 0.664)
    colonnade(t.at(0, 0, 2.143), 11.992, 0.15, 4.123, 7)
    colonnade(t.at(0, 0, 2.104), 11.992, 4.963, h - 5.435, 7)
    portico(t.at(0, 0, 2.639), 12.41, h + 0.103)
    t.block(0xefaa5d, 0, 5.483, 0.127, w + 0.21, 0.082, 0.267, GLOW)
    t.block(cream, 0, 5.337, 0.171, w + 0.47, 0.225, 0.246)
    for (let j = 0; j < 4; j++)
      t.block(stone, 0, 0.078 + j * 0.124, 3.095 - j * 0.452, 13.22, 0.127, 1.698, PAVE)
  }
  p.tower(cream, 0, h + 4.22, 0, 0.035, 0.067, 5.818, 9)
  p.block(0x1255a1, 1.45, h + 6.218, 0, 2.8, 1.673, 0.066)
  p.block(0xfbd235, 1.45, h + 6.338, 0, 2.85, 0.218, 0.098, GLOW)
  p.block(0xfbd235, 0.943, h + 6.218, 0, 0.244, 1.674, 0.104, GLOW)
}
function monument(p) {
  // A bronze horse and a little fox in a laurel crown.
  p.oval(0xaa9078, 0, 0.012, 0, 9.363, 6.826, 40, PAVE)
  for (const r of [6.4, 6.1, 3.89]) {
    const at = (t) => [r * Math.cos(t), 0.045, r * 0.69 * Math.sin(t)]
    for (let i = 0; i < 40; i++) p.beam(0xf1bd53, at((i * TAU) / 40), at(((i + 1) * TAU) / 40), 0.067, 0.042)
  }
  for (let i = 0; i < 5; i++)
    p.block(i % 2 ? 0x998577 : 0xc0a587, 0, 0.164 + i * 0.243, 0, 5.036 - i * 0.495, 0.297, 3.565 - i * 0.371)
  p.block(0x4b5f5c, 0, 2.181, 0, 3.08, 2.143, 1.696)
  p.block(0xdaa746, 0, 3.26, 0, 3.322, 0.218, 1.948, GLOW)
  p.block(0x204745, 0, 3.458, 0, 3.601, 0.237, 2.079)
  p.sign('B U M P', 0, 2.171, 0.862, 2.659, 0.732, '#ffda72')
  const g = p.at(0, 3.56, 0, -0.355),
    verdigris = 0x207365
  g.round(verdigris, 0, 1.295, 0, 1.474, 0.654, 0.547, 12, 6)
  g.round(verdigris, 0.91, 1.745, 0, 0.556, 0.854, 0.486, 10, 6)
  g.round(verdigris, 1.351, 2.52, 0, 0.696, 0.412, 0.364, 9, 5)
  for (const s of both) {
    g.beam(verdigris, [-0.8, 1.18, s * 0.39], [-1.285, 0.62, s * 0.37], 0.228)
    g.beam(verdigris, [-1.285, 0.62, s * 0.37], [-1.021, 0.009, s * 0.371], 0.168)
    g.beam(verdigris, [0.98, 1.131, s * 0.302], [1.442, 0.585 + s * 0.365, s * 0.307], 0.217)
    g.beam(verdigris, [1.442, 0.585 + s * 0.365, s * 0.307], [1.292, 0.365 + s * 0.352, s * 0.374], 0.17)
    g.tower(verdigris, 1.088, 2.869, s * 0.247, 0.018, 0.176, 0.481, 7)
    g.beam(brass, [0.11, 2.034, s * 0.46], [0.998, 2.336, s * 0.459], 0.05)
  }
  g.beam(verdigris, [-1.23, 1.49, 0], [-1.81, 0.573, 0], 0.284)
  g.round(verdigris, -0.087, 2.071, 0, 0.449, 0.729, 0.524, 9)
  g.round(brass, 0, 2.974, 0, 0.678, 0.572, 0.586, 10, 7)
  for (const s of both) {
    g.tower(brass, -0.137, 3.507, s * 0.363, 0.018, 0.341, 0.61, 5)
    g.stone(0x243333, 0.433, 3.024, s * 0.381, 0.107)
  }
  g.round(0x163a35, 0.618, 2.922, 0, 0.163, 0.116, 0.107)
  for (let j = 0; j < 12; j++)
    parkLamp(p, 8.366 * Math.cos((j * TAU) / 12), 0, 5.285 * Math.sin((j * TAU) / 12), 0.741)
}
function rooftop(b) {
  const p = b.at(0, level, 0)
  const h = campusBlock(p, 35.571, 27.657, 5, {
    c: 0xe4b57c,
    finish: 0,
    step: 1.789,
    entry: true,
    ribbon: true,
    detail: 1,
    cap: 0x45545d
  })
  p.block(0x133e42, 0, h + 0.313, 0, 35.978, 0.867, 27.971)
  p.block(0xc38331, 0, h + 0.633, 0, 36.213, 0.196, 28.262)
  p.block(0x3c3740, 0, h + 0.711, 0, 35.986, 0.123, 28.12)
  p.block(0x1c3234, 0, h - 0.863, -14.092, 11.632, 1.913, 0.237)
  p.at(0, h - 0.875, -14.251, Math.PI).sign('BIRD CONSULTING GROUP', 0, 0, 0, 11.318, 1.315, '#fcdb7d')
  for (const s of both) {
    const g = b.at(17.866 * s, -0.61, 0, s * HALF)
    g.block(dark, 0, 0.561, 0, 28.127, 1.289, 0.386)
    g.block(0xd8af4b, 0, 1.226, 0, 28.14, 0.128, 0.482, GLOW)
    fence(g, [-13.92, 1.24, 0], [13.92, 1.24, 0], 0.566, brass, 0.051, 1.156)
    // Small cooling bank and a slender microwave dish.
    for (let j = 0; j < 4; j++) {
      const q = b.at(s * 15.53, -0.573, j * 2.063 - 2.115)
      q.block(0x283742, 0, 0.43, 0, 1.76, 0.842, 1.792)
      q.block(0x809189, 0, 0.89, 0, 1.9, 0.111, 1.867)
      q.tower(0x1a2535, 0, 0.965, 0, 0.692, 0.695, 0.071, 28)
      for (let k = 0; k < 5; k++)
        q.at(0, 1.013, 0, (k * TAU) / 5).block(0x4b6062, 0, 0.047, 0.347, 0.18, 0.093, 0.495)
      q.tower(0x929ba5, 0, 1.075, 0, 0.121, 0.171, 0.138, 16)
      for (let k = -4; k <= 4; k++)
        q.block(0x849396, k * 0.15, 1.155, 0, 0.028, 0.031, 2 * Math.sqrt(0.695 ** 2 - (k * 0.15) ** 2))
      for (let k = 0; k < 4; k++) q.block(0x55676e, -s * 0.91, 0.21 + k * 0.153, 0, 0.086, 0.084, 1.55)
    }
    const dish = b.at(15.81 * s, -0.596, 10.522, s * 0.773)
    dish.block(0x273237, 0, 0.14, 0, 2.221, 0.29, 2.014)
    dish.tower(0x9a9da6, 0, 0.964, 0, 0.098, 0.182, 1.629, 10)
    dish.round(0xe5e2d2, 0, 2.16, 0, 1.264, 1.174, 0.248, 28, 14)
    dish.beam(0x728088, [0, 1.173, 0.042], [0, 2.229, 0.957], 0.082)
    dish.tower(0xd3a43e, 0, 2.25, 0.947, 0.158, 0.126, 0.268, 9)
    // Corner topiary boxes.
    for (let k = 0; k < 6; k++) {
      const x = s * (9.51 + k * 1.016)
      const t = b.at(x, -0.596, 12.782)
      t.block(0x163c32, 0, 0.329, 0, 1.021, 0.665, 1.228)
      t.block(brass, 0, 0.672, 0, 1.059, 0.098, 1.271)
      bushes(t, 0, 0.738, 0, 0.592, 'park', 5)
      t.round(0xffcf66, 0, 1.034, -0.576, 0.068, 0.082, 0.065, 6, 4, GLOW)
    }
  }
}
function bridge(b) {
  const g = b.at(0, level, -48.892, HALF)
  g.block(0xc2a477, 0, -0.18, 0, 24.17, 0.45, 7.656)
  for (const s of both) g.block(0xffdf85, 0, -0.279, s * 3.811, 24.34, 0.096, 0.12, GLOW)
  for (let i = -1; i <= 1; i++) {
    const q = g.at(i * 7.836, 0, 0)
    for (const s of both) {
      q.block(0xb89779, s * 3.519, -1.33, 0, 1.111, 2.284, 7.592, PAVE)
      const arch = q.at(0, -1.781, s * 3.741)
      for (let j = 0; j < 14; j++) {
        const pt = (k) => [Math.cos((k * Math.PI) / 14) * 3.209, Math.sin((k * Math.PI) / 14) * 1.496, 0]
        arch.beam(0xeab96c, pt(j), pt(j + 1), 0.222, 0.28)
      }
      parkLamp(q, -2.718, 0.23, s * 3.54, 0.823)
    }
  }
  street(
    g,
    [
      [-12.457, 0],
      [12.547, 0]
    ],
    4.861,
    0.036,
    true
  )
  for (const s of both)
    fence(g, [-12.107, 0.135, s * 3.718], [12.107, 0.135, s * 3.718], 0.697, 0x917969, 0.073, 0.791)
}
export function torg(b, root, animate) {
  rooftop(b)
  b.block(0x766573, 0, level - 2.019, 51, 236, 4.023, 177, PAVE)
  b.block(0x887574, 0, level - 2.019, -99, 236, 4.023, 79.684, PAVE)
  b.plane(0x152442, 0, level - 1.964, -48.131, 244, 25.389, WATER)
  for (let k = 0; k < 250; k++) {
    const x = (b.r() - 0.5) * 92
    b.plane(
      k % 4 === 0 ? 0xffb353 : 0x586381,
      x,
      level - 1.926 + b.r() * 0.026,
      -37.915 - b.r() * 20.981,
      0.138 + b.r() * 0.88,
      0.06 + b.r() * 0.051,
      k % 4 === 0 ? GLOW : 0
    )
  }
  bridge(b)
  const u = b.at(0, level, 0)
  opera(u.at(-33.566, 0, -25.472, HALF, 0.827))
  palace(u.at(33.821, 0, -25.317, -HALF), 19.552, 14.614, 0xf1b092, 5)
  palace(u.at(0, 0, -77.371), 53.173, 19.615, 0xe5a968, 7)
  palace(u.at(40, 0, -79.184, 0.261), 19.44, 17.48, 0xebaa75, 6)
  monument(u.at(0.342, 0.024, -25.952))
  street(
    u,
    [
      [-103, -34.154],
      [-14.35, -34.154],
      [-11.912, -33.491],
      [-10.967, -31.441],
      [-10.967, -17.62]
    ],
    3.865,
    0.021,
    true
  )
  street(
    u,
    [
      [-72, -17.534],
      [19.71, -17.534],
      [22.91, -20.151],
      [22.91, -30.971],
      [20.66, -33.647],
      [0, -34.146],
      [-14, -34.146]
    ],
    3.632,
    0.056,
    true
  )
  street(
    u,
    [
      [-95, 22.97],
      [83, 22.97]
    ],
    4.113,
    0.074,
    true
  )
  for (let j = -4; j <= 4; j++) {
    const x = 4.33 * j
    u.block(0xb7a584, x, 0, 18.033, 0.078, 0.06, 3.674)
    if (j !== 0 && j % 3 !== 1) car(u, x + 0.917, 0.074, 18.152, HALF, u.pick(paint), 0.794)
    if (j % 2 === 0 && j) parkLamp(u, x, 0.017, 15.971, 1.02)
  }
  for (const s of both) {
    street(
      u,
      [
        [s * 22.4, -15.634],
        [s * 22.4, 93]
      ],
      5.377,
      0.021,
      true
    )
    for (let i = 0; i < 6; i++) {
      const t = u.at(s * 33.566, 0, -8.44 + 10.119 * i, -s * HALF)
      tenement(t, 9.924, 12.166, i === 2 ? 7 : i % 2 === 0 ? 5 : 6, {
        night: true,
        detail: 1,
        c: b.pick([0xb0755b, 0x88504e, 0xdaa35d, 0x916053]),
        cap: b.pick([0x374853, 0x3f8671, 0x2a383f, 0x6e4743])
      })
      parkLamp(t, 0, 0.061, 6.964)
      broadleaf(t, 3.778, 0.057, 7.352, 1.32, 'royal', 1)
    }
    for (let i = 0; i < 5; i++) {
      const x = s * (i * 3.907 + 4.926)
      parkLamp(u, x, 0.021, -20.681, 0.875)
      if (i > 2) broadleaf(u, x, 0.018, -27.77, 1.003, 'royal', 1)
      parkLamp(u, x, 0.019, -37.18, 1.044)
      if (i % 2) cycleRack(u, x, 0.038, -15.299, 5, 0, 0.731)
    }
    for (let i = -3; i < 4; i++) {
      const p = u.at(s * (47.721 + b.r() * 4.15), 0.013, i * 11.563, -s * HALF)
      const h = campusBlock(p, 10.91, 10.552, 6 + ((b.r() * 6) | 0), {
        c: 0x374853,
        finish: 0,
        ribbon: true,
        detail: 0
      })
      p.block(0xffcb56, 0, h, 0, 11.112, 0.119, 10.833, GLOW)
      glassHall(p, 0, h, 0, 7.275, 1.593, 7.762, 0x3a4657, 0x85959a, true)
    }
  }
  for (let i = -1; i <= 1; i++)
    tenement(u.at(i * 12.627, 0.01, 31.072, Math.PI), 12.365, 9.648, 6, { night: true, c: 0xdb8d6a })
  // Regency spires peeking through the distant street grid.
  for (const [x, z, h] of [
    [-35, -63, 33],
    [25, -61, 29],
    [60, 12, 36],
    [-13, 53, 26]
  ]) {
    const v = u.at(x, 0, z)
    v.block(0x974d3a, 0, h * 0.27, 0, 6.77, h * 0.54, 6.98)
    v.block(0xffac4b, 0, h * 0.542, 0, 7.501, 0.17, 7.56, GLOW)
    for (let i = 0; i < 4; i++) {
      const t = v.at(0, 0, 0, i * HALF)
      t.block(0xc19569, 0, h * 0.428, 3.51, 6.89, 0.393, 0.17)
      for (const s of both) {
        t.block(0xb07040, s * 3.093, h * 0.256, 3.544, 0.425, h * 0.522, 0.247)
        for (let k = 0; k < 3; k++)
          windowBay(t, s * 1.517, k * 3.299 + 3.403, 3.527, 0.978, 1.891, k % 2 === 0, 1, 0xb98754)
      }
      const d = t.at(0, h * 0.481, 3.523)
      d.round(0xffd47b, 0, 0, 0, 1.483, 1.477, 0.106, 12, 8, GLOW)
      d.round(0x173344, 0, 0, 0.062, 1.334, 1.355, 0.131, 12, 8)
      d.beam(cream, [-0.77, 0.521, 0.231], [0, 0, 0.231], 0.117, 0.092, GLOW)
      d.beam(cream, [0, 0, 0.231], [0.446, 0.921, 0.231], 0.117, 0.092, GLOW)
      for (let q = 0; q < 12; q++)
        d.stone(
          brass,
          1.122 * Math.cos((q * TAU) / 12),
          1.122 * Math.sin((q * TAU) / 12),
          0.219,
          0.079,
          0.112,
          0.054,
          4,
          GLOW
        )
    }
    v.turn(
      copper,
      0,
      h * 0.54,
      0,
      [
        [0, 4.597],
        [1.11, 4.2],
        [2.49, 2.179],
        [5.031, 2.199],
        [7, 1.498],
        [h * 0.466, 0]
      ],
      8
    )
    v.round(0xffdf6f, 0, h, 0, 0.379, 0.384, 0.376, 8, 5, GLOW)
    for (let j = 0; j < 8; j++)
      v.at(0, h * 0.54, 0, (j * TAU) / 8).pane(0xffbb64, 0, 3.711, 2.057, 0.744, 1.94, GLOW)
  }
  for (let j = 0; j < 6; j++)
    drive(
      b,
      root,
      animate,
      [-90, -16.716],
      [20, -16.716],
      4.2 + j * 0.349,
      j % 2 ? 0xffb72d : 0x465870,
      'car',
      0.786,
      0.132 * j,
      level + 0.137
    )
  drive(b, root, animate, [0.878, -61], [0.878, -34.18], 3.799, 0xe44a29, 'bus', 0.651, 0.16, level + 0.152)
  for (const s of both) {
    visitor(u, s * 6.71, 0.036, -22.11, s * -2.32, s > 0 ? 1 : 2, 0x203347, 1.221, { suit: true })
    visitor(u, s * 5.461, 0.043, -23.67, s * 0.566, s > 0 ? 0 : 3, 0x254852, 1.187, { suit: true })
    visitor(u, s * 9.781, 0.041, -28.36, s * 1.521, 1, 0x27334b, 1.062, { wave: true, suit: true })
    pedestrian(
      b,
      root,
      animate,
      [
        [s * 14, -26.672],
        [s * 8, -32.15],
        [s * 2.916, -32.33]
      ],
      level + 0.116,
      { kind: s > 0 ? 0 : 2, coat: 0x182632, suit: true, scale: 1.307, phase: s > 0 ? 0.121 : 0.616 }
    )
    pedestrian(
      b,
      root,
      animate,
      [
        [s * 19.14, 12],
        [s * 19.1, 1.4],
        [s * 19.17, -14.917]
      ],
      level + 0.06,
      { kind: s > 0 ? 1 : 3, coat: 0x163c46, suit: true, scale: 1.083, phase: s > 0 ? 0.417 : 0.817 }
    )
  }
  // Parapet lights continue down both quays, with pairs of trees
  // defining the corners where the stone bridge meets the square.
  for (const s of both)
    for (let k = 0; k < 12; k++) {
      const x = s * (6.287 + k * 4.41)
      u.block(0x97806b, x, 0.083, -37.377, 4.426, 0.276, 0.329)
      if (k % 2 === 0) parkLamp(u, x, 0.093, -36.827, 1.184)
      u.block(0x987e6a, x, 0.114, -59.564, 4.398, 0.255, 0.303)
      if (k % 2 === 1) parkLamp(u, x, 0.144, -60.373, 1.121)
      if (k > 0 && Math.abs(x + 35) > 3.59 && Math.abs(x - 25) > 4.332)
        broadleaf(u, x, 0.073, -63.84, 0.771 + b.r() * 0.263, 'royal', 1)
    }
  suburbs(b, {
    night: true,
    y: level,
    dist: 66,
    industrial: true,
    colors: [0x554453, 0x40384f, 0x484360, 0x3c3048]
  })
}
