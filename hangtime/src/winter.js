import { visitor, friend, pedestrian } from './crowd.js'
import { TAU } from './kit.js'
import { GLOW, PAVE, WOOD, GLASS, SNOW, HALF, both, tint } from './model.js'
import { campusBlock, glassHall, suburbs, ridge } from './architecture.js'
import { windowBay } from './stad.js'
import { street, path, bench, parkLamp, fir, mountains } from './gardens.js'
import { cycleRack, drive, car, paint, moving } from './traffic.js'
const granite = 0xa28772,
  cream = 0xffdeb1,
  slate = 0x364454,
  verdigris = 0x49766e,
  snow = 0xdee6ff,
  glow = 0xffbe66

function gothic(g, x, y, z, w, h, warm = true) {
  const p = g.at(x, y, z),
    top = h - 0.456 * w,
    c = warm ? p.pick([0xffc55b, 0xffe09a, 0xffda79]) : 0x284369
  p.pane(0x362a3e, 0, top * 0.5, 0.018, w + 0.074, top + 0.072)
  p.pane(c, 0, top * 0.5, 0.04, w, top, warm ? GLOW : GLASS)
  p.tri(c, [-w / 2, top, 0.04], [w / 2, top, 0.04], [0, h, 0.04], warm ? GLOW : GLASS)
  for (const s of both) {
    p.block(cream, s * (w / 2 + 0.045), top * 0.5, 0.047, 0.112, top, 0.127)
    p.beam(cream, [s * (w / 2 + 0.047), top, 0.055], [0, h + 0.034, 0.055], 0.114, 0.135)
    p.pane(slate, w * s * 0.186, top * 0.53, 0.08, 0.043, top * 1.041)
  }
  for (const k of [0.35, 0.68, 1]) p.pane(slate, 0, top * k, 0.081, w, 0.055)
  p.block(cream, 0, 0.026, 0.071, w + 0.329, 0.098, 0.25)
  p.block(snow, 0, 0.107, 0.114, w + 0.35, 0.081, 0.256, SNOW)
}
function turret(g) {
  g.tower(granite, 0, 4.26, 0, 0.991, 1.14, 8.52, 8)
  for (const [y, w, d, c] of [
    [0.45, 1.218, 0.972, 0x715e5b],
    [3.199, 1.145, 0.143, cream],
    [7.511, 1.085, 0.256, cream],
    [7.715, 1.184, 0.12, snow],
    [8.133, 1.258, 0.694, granite],
    [8.596, 1.34, 0.212, cream],
    [8.792, 1.258, 0.194, snow]
  ]) {
    g.tower(c, 0, y, 0, w, w, d, 8)
  }
  g.tower(granite, 0, 9.947, 0, 1.128, 1.123, 2.267, 8)
  for (let i = 0; i < 8; i++) {
    const t = g.at(0, 0, 0, ((i + 0.5) * TAU) / 8)
    t.block(0xc79f74, 0.351, 9.919, 0.99, 0.147, 2.147, 0.195)
    t.pane(glow, 0, 9.906, 1.058, 0.321, 1.329, GLOW)
    t.block(slate, 0, 9.9, 1.085, 0.035, 1.36, 0.07)
    t.block(cream, 0, 9.235, 1.09, 0.496, 0.146, 0.166)
    if (i % 2 === 0) t.pane(0x483948, 0, 4.857, 1.057, 0.155, 1.447)
    t.tower(cream, 0.399, 10.972, 1.096, 0.017, 0.172, 1.099, 6)
    t.block(glow, 0, 7.922, 1.208, 0.127, 0.218, 0.084, GLOW)
  }
  g.turn(
    verdigris,
    0,
    0,
    0,
    [
      [11.071, 1.258],
      [11.25, 1.369, 1.369, snow],
      [11.419, 1.322],
      [12.315, 0.753],
      [14.32, 0.209],
      [14.867, 0]
    ],
    8
  )
  for (let i = 0; i < 8; i++) {
    const t = g.at(0, 0, 0, (i * TAU) / 8)
    t.beam(cream, [0, 11.4, 1.313], [0, 12.33, 0.774], 0.068)
    t.beam(snow, [0, 12.33, 0.764], [0, 14.716, 0.11], 0.063)
  }
  g.tower(cream, 0, 15.091, 0, 0.014, 0.038, 0.844, 6)
  g.round(0xffce5a, 0, 14.844, 0, 0.117, 0.145, 0.139, 8, 4, GLOW)
}
// Stone wings return into the campus behind the front gable.
export function hovedbygget(g) {
  const wingW = 15.7,
    h = 7.311,
    d = 6.83
  for (const s of both) {
    const w = g.at(s * 12.081, 0, 0)
    w.block(granite, 0, h / 2, 0, wingW, h, d, PAVE)
    w.block(0x725359, 0, 0.496, 0, wingW + 0.13, 0.992, d + 0.252)
    for (const y of [1.356, 3.025, 5.459, 7.162]) w.block(0xb8a898, 0, y, 0, wingW + 0.144, 0.184, d + 0.304)
    for (let j = -2; j <= 2; j++) {
      const t = w.at(j * 2.925, 0, d / 2 + 0.017)
      t.block(0x786756, -1.36, h * 0.507, 0.085, 0.232, h - 0.28, 0.422)
      t.block(0xe2c89b, -1.359, h * 0.51, 0.297, 0.115, h - 0.245, 0.091)
      t.pane(0x493437, 0, 0.697, 0.108, 1.84, 0.669)
      for (const k of both) {
        windowBay(t, k * 0.474, 2.16, 0.069, 0.729, 1.164, t.r() < 0.57, 1, 0xcbb398)
        gothic(t, k * 0.475, 3.325, 0.074, 0.729, 1.912, j !== 1 || s === 1)
        windowBay(t, k * 0.473, 6.261, 0.077, 0.692, 0.93, t.r() > 0.41, 1, 0xcab49c)
      }
      t.block(0xdda96c, 0, 7.176, 0.186, 2.596, 0.075, 0.11, GLOW)
    }
    ridge(w, wingW + 0.091, d + 0.242, h, 2.551, 0xa7bce2, granite, true)
    const rear = w.at(s * 4.151, 0, -6.83, HALF)
    const top = campusBlock(rear, 17.221, 7.249, 4, {
      c: granite,
      pitch: 2.366,
      step: 1.715,
      snow: true,
      finish: PAVE,
      cap: 0xb3c9ee
    })
    for (let j = 0; j < 2; j++) rear.block(slate, j * 6.73 - 2.926, top + 2.245, -1.399, 0.887, 1.393, 0.723)
    for (let k = 0; k < 7; k++) {
      const b = w.at(k * 2.136 - 6.43, 0, 4.335)
      b.stone(0x235247, 0, 0.603, 0, 1.643, 0.763, 0.933)
      b.stone(snow, 0, 1.155, 0, 1.324, 0.365, 0.817, 7, SNOW)
    }
    turret(g.at(s * 4.558, 0, 4.469))
  }
  const main = g.at(0, 0, 0.54)
  main.block(granite, 0, h / 2, -3.143, 9.192, h, 13.877, PAVE)
  ridge(main.at(0, h * 0.013, -3.147, HALF), 13.899, 9.139, 7.221, 4.027, snow, granite, true)
  const t = g.at(0, 0, 4.52)
  t.block(granite, 0, h * 0.5, -0.133, 9.63, h, 1.362, PAVE)
  t.tri(granite, [-4.789, h - 0.034, 0.541], [4.789, h - 0.034, 0.541], [0, 11.343, 0.541], PAVE)
  for (const s of both) {
    t.beam(cream, [s * 4.826, h - 0.095, 0.631], [0, 11.397, 0.631], 0.247, 0.278)
    t.beam(snow, [s * 4.826, h + 0.086, 0.693], [0, 11.539, 0.693], 0.119, 0.312)
    for (let j = 0; j < 3; j++) {
      const x = s * (2.864 + j * 0.391)
      t.block(cream, x, 3.467, 0.651, 0.153, 6.926, 0.276)
      t.block(snow, x, 6.951, 0.65, 0.218, 0.083, 0.341)
    }
    windowBay(t, s * 3.248, 1.956, 0.606, 0.616, 1.47, true, 1)
  }
  for (let j = -1; j <= 1; j++) gothic(t, j * 1.626, 4.418, 0.593, 1.152, j === 0 ? 3.371 : 2.872)
  t.block(0x684943, 0, 1.534, 0.651, 4.32, 3.051, 0.361)
  for (const s of both) {
    const p = t.at(s * 0.884, 0, 0.858)
    p.block(0x412e27, 0, 1.536, 0, 1.725, 2.955, 0.171)
    for (let i = -1; i <= 1; i++) p.pane(glow, i * 0.426, 1.871, 0.103, 0.323, 1.771, GLOW)
    p.block(brassColor, 0, 1.825, 0.161, 0.136, 1.429, 0.076)
    t.block(cream, s * 2.013, 1.571, 0.816, 0.293, 3.041, 0.557)
    t.beam(cream, [s * 2.218, 3.112, 0.879], [0, 4.092, 0.879], 0.246, 0.327)
  }
  for (let i = 0; i < 10; i++) {
    const a = (i * Math.PI) / 10,
      q = ((i + 1) * Math.PI) / 10
    t.tri(
      glow,
      [1.613 * Math.cos(a), 2.914 + 0.781 * Math.sin(a), 0.904],
      [1.613 * Math.cos(q), 2.914 + 0.781 * Math.sin(q), 0.904],
      [0, 2.914, 0.904],
      GLOW
    )
  }
  t.round(0x322743, 0, 8.96, 0.661, 0.773, 0.773, 0.131, 14, 7)
  t.arch(cream, 0, 8.96, 0.81, 0.743, 0.097, 0.122, 22)
  for (let j = 0; j < 8; j++)
    t.stone(
      0xffd461,
      0.473 * Math.sin((j * TAU) / 8),
      8.96 + 0.473 * Math.cos((j * TAU) / 8),
      0.827,
      0.152,
      0.152,
      0.059,
      6,
      GLOW
    )
  for (let i = 0; i < 6; i++)
    t.block(0xb3b2b4, 0, 0.055 + i * 0.101, 2.189 - i * 0.264, 5.654 - i * 0.167, 0.13, 1.279)
  const rear = g.at(0, 0, -14)
  campusBlock(rear, 23, 7, 3, { ribbon: true, cap: snow, snow: true, c: 0xa59a87, finish: 0 })
  glassHall(rear, 0, 5.46, 0, 11.724, 1.357, 4.75, 0x416381, slate, true)
}
const brassColor = 0xe49a4b
function icicles(b, x, y, z, direction) {
  const p = b.at(x, y, z, direction)
  for (let i = 0; i < 45; i++) {
    const t = p.at(i * 0.312, 0, 0)
    t.turn(
      0x92d8fc,
      0,
      0,
      0,
      [
        [-0.101 - b.r() * 0.484, 0],
        [0.032, 0.074]
      ],
      5
    )
  }
}
function snowman(b, x, z, turn) {
  const g = b.at(x, -0.56, z, turn)
  const ink = 0x172539,
    red = 0xda3142
  for (let j = 0; j < 3; j++)
    g.round(
      0xfffcf6,
      0,
      0.547 + j * 0.743,
      0,
      0.721 - j * 0.136,
      0.724 - j * 0.157,
      0.719 - j * 0.134,
      14,
      8,
      SNOW
    )
  g.tower(ink, 0, 2.565, 0, 0.294, 0.306, 0.521, 12)
  g.tower(ink, 0, 2.373, 0, 0.511, 0.499, 0.082, 14)
  g.tower(red, 0, 2.463, 0, 0.321, 0.321, 0.111, 12)
  g.tower(red, 0, 1.739, 0, 0.48, 0.539, 0.181, 14)
  g.beam(red, [0.24, 1.69, 0.421], [0.456, 1.057, 0.544], 0.162, 0.097)
  g.beam(0xf7770f, [0, 2.058, 0.414], [0, 2.019, 0.82], 0.114)
  for (const s of both) {
    g.round(ink, s * 0.168, 2.161, 0.414, 0.054, 0.061, 0.04)
    g.beam(0x67413a, [s * 0.443, 1.33, 0], [s * 1.164, 1.854, 0], 0.066)
    g.beam(0x67413a, [s * 0.927, 1.69, 0], [s * 0.992, 1.979, 0], 0.054)
    g.stone(0xe96f66, s * 0.259, 2.02, 0.374, 0.067, 0.051, 0.026)
  }
  for (let k = -2; k <= 2; k++) g.stone(ink, k * 0.078, 1.918 + k * k * 0.014, 0.416, 0.023)
  for (let k = 0; k < 3; k++) g.stone(ink, 0, 0.565 + k * 0.418, k === 0 ? 0.737 : 0.618, 0.068)
}
function skis(b, x, y, z, a, c) {
  const p = b.at(x, y, z, a)
  for (const s of both) {
    const at = (t) => [s * (t - 0.49) * 0.81, t * 2.691, -t * 0.316]
    p.beam(c, at(0), at(0.98), 0.18, 0.092)
    p.beam(0xfeecbe, at(0.83), at(0.88), 0.192, 0.099)
    p.beam(0x163038, at(0.42), at(0.58), 0.173, 0.205)
    p.round(c, ...at(0.98), 0.092, 0.153, 0.094)
    p.beam(0x183454, [s * 0.521, 0, 0.107], [s * 0.537, 1.977, 0.061], 0.034)
    p.tower(0x344671, s * 0.537, 1.936, 0.059, 0.049, 0.047, 0.293, 7)
  }
}
function cafe(b, x, z, a) {
  const g = b.at(x, -0.513, z, a)
  const red = 0x95332c
  g.block(red, 0, 1.186, 0, 4.72, 2.561, 3.12, WOOD)
  for (let i = 0; i < 10; i++) g.block(0xb56b48, 0, i * 0.227, 1.588, 4.791, 0.06, 0.092, WOOD)
  g.block(0x512f2e, 0, 1.589, 1.62, 3.621, 1.679, 0.18)
  g.block(glow, 0, 1.68, 1.781, 3.412, 1.257, 0.051, GLOW)
  g.block(0x5c4540, 0, 1.102, 1.935, 4.162, 0.165, 0.814, WOOD)
  for (const s of both) {
    g.block(cream, s * 2.273, 1.254, 1.642, 0.167, 2.685, 0.166)
    g.block(slate, s * 0.781, 1.619, 1.864, 0.064, 1.064, 0.064)
    g.tower(slate, s * 0.825, 1.449, 1.969, 0.174, 0.126, 0.566, 9)
    g.tower(cream, s * 1.116, 1.294, 2.011, 0.092, 0.077, 0.222, 8)
    g.round(0xffce65, s * 2.261, 1.888, 1.854, 0.157, 0.234, 0.174, 8, 5, GLOW)
  }
  ridge(g.at(0, 0, 0, HALF), 3.682, 5.197, 2.39, 1.581, snow, red, true)
  g.block(0x833d32, 1.121, 3.84, -0.539, 0.542, 1.731, 0.631)
  g.block(snow, 1.121, 4.721, -0.539, 0.714, 0.181, 0.714, SNOW)
  g.block(0x184553, 0, 2.653, 1.997, 3.438, 0.671, 0.142)
  g.sign('Kakao  •  Vafler', 0, 2.646, 2.084, 3.212, 0.535, '#ffedaf')
  for (const s of both) {
    for (let k = 0; k < 8; k++)
      g.round(
        k % 2 ? glow : 0xfff5c3,
        s * (0.234 + k * 0.313),
        3.76 - k * 0.181,
        2.035,
        0.061,
        0.073,
        0.077,
        6,
        4,
        GLOW
      )
  }
}
function pennant(b, x, y, z) {
  const p = b.at(x, y, z, 0.07)
  p.tower(0xa3adb2, 0, 3.861, 0, 0.036, 0.069, 7.773, 9)
  p.round(0xffeab4, 0, 7.797, 0, 0.099, 0.129, 0.101, 8, 4, GLOW)
  const q = p.at(-1.35, 6.478, 0)
  q.block(0xd22133, 0, 0, 0, 2.719, 1.911, 0.032)
  for (let i = 0; i < 2; i++) {
    const t = i ? 0.244 : 0.431,
      c = i ? 0x182a61 : 0xfffae7
    q.block(c, 0, 0, 0, 2.72, t, 0.053 + 0.047 * i)
    q.block(c, 0.39, 0, 0, t, 1.911, 0.065 + 0.046 * i)
  }
}
export function winter(b, root, animate) {
  b.plane(0xc3cdf1, 0, -0.663, 0, 284, 284, SNOW)
  // Split level terrace stepping down into the park.
  b.block(0xb1a4a2, 0, -0.02, -45.47, 118.85, 1.198, 52.51, PAVE)
  b.plane(0xedf6ff, 0, 0.61, -45.47, 118.921, 52.516, SNOW)
  b.block(0xada59e, 0, -0.123, -19.135, 53.233, 0.997, 1.051)
  b.block(snow, 0, 0.454, -19.013, 53.313, 0.245, 1.347, SNOW)
  for (let k = 0; k < 9; k++) {
    b.block(0x727e98, 0, -0.541 + 0.134 * k, -16.63 - k * 0.355, 6.764 - k * 0.086, 0.169, 0.37)
    b.block(0xc6d3e3, 0, -0.47 + 0.134 * k, -16.55 - k * 0.355, 6.75 - k * 0.086, 0.04, 0.159)
  }
  hovedbygget(b.at(0, 0.574, -33.385, 0, 0.94))
  icicles(b, 5.22, 7.52, -29.948, 0)
  icicles(b, -18.408, 7.52, -29.948, 0)
  const ring = Array.from({ length: 31 }, (_, i) => [
    21.87 * Math.cos((-i * Math.PI) / 30),
    -26.722 + 7.163 * Math.sin((i * Math.PI) / 30)
  ])
  street(b, ring, 2.56, 0.647, true, true)
  street(
    b,
    [
      [-89, -25.711],
      [-19.12, -25.711],
      [-12, -24.64],
      [12, -24.64],
      [19.12, -25.711],
      [88, -25.711]
    ],
    2.73,
    0.704,
    true,
    true
  )
  for (let i = -5; i <= 5; i++) b.plane(0xfffff2, i * 0.477, 0.767, -24.668, 0.256, 2.657)
  for (const s of both) {
    pennant(b, 9.45 * s, 0.627, -21.114)
    cycleRack(b, 14.875 * s, 0.641, -22.163, 7)
    for (let j = 0; j < 6; j++) car(b, s * (25.736 + 2.095 * j), 0.647, -29.51, HALF, b.pick(paint), 0.893)
    for (let j = 0; j < 5; j++) {
      const x = s * (j * 3.49 + 5.99)
      parkLamp(b, x, 0.657, -19.694, 0.838)
    }
    const p = b.at(s * 37.65, 0.587, -42.43, s * 0.18)
    const h = campusBlock(p, 22, 11.76, 4, { snow: true, entry: true, cap: snow, c: 0xa37966, detail: 1 })
    for (let j = 0; j < 5; j++) {
      const q = p.at(j * 4.281 - 8.518, h, 0)
      glassHall(q, 0, 0, 0, 2.761, 0.842, 9.315, 0xacd2dc, 0x97a3b4, true)
      q.block(snow, 0, 1.025, 0, 3.143, 0.186, 9.692, SNOW)
    }
    campusBlock(p.at(s * 5.99, 0, -10.32, HALF), 12, 7.797, 5, {
      snow: true,
      ribbon: true,
      cap: snow,
      c: 0x877872
    })
    campusBlock(b.at(s * 13, 0.587, -60), 25, 10, 4, { snow: true, cap: snow, c: 0x906551, detail: 0 })
    for (let j = 0; j < 11; j++) {
      const x = s * (5.214 + j * 4.41)
      fir(b, x, 0.6, -54.277, 1.23 + b.r() * 0.749, true, 1)
    }
    cafe(b, s * 20.107, -11.611, -s * 0.69)
    // One marker stands next to each approach, like the blue campus pylons.
    const pillar = b.at(6.228 * s, -0.52, -15.917, -s * 0.228)
    pillar.block(0x11428e, 0, 1.786, 0, 2.451, 3.713, 0.591)
    pillar.block(snow, 0, 3.682, 0, 2.606, 0.151, 0.738, SNOW)
    pillar.block(glow, 0, 0.278, 0.308, 2.187, 0.103, 0.047, GLOW)
    pillar.sign('NTNU', 0, 2.961, 0.322, 2.275, 0.869, '#f2fdff', null, 791)
    pillar.sign('Gløshaugen', 0, 2.147, 0.321, 2.249, 0.485, '#e7fcff')
    pillar.sign(s > 0 ? '↗' : '↖', 0, 1.227, 0.321, 1.242, 0.832, '#caeeff')
    snowman(b, 7.815 * s, -11.296, -s * 0.486)
    bench(b, s * 10.573, -0.541, -9.985, -s * 0.388, 1.235)
    skis(b, 10.396 * s, -0.523, -9.253, -s * 0.388, s === 1 ? 0xffad20 : 0xfe3535)
    for (let j = 0; j < 5; j++) {
      const x = s * (7.213 + j * 0.926)
      b.stone(snow, x, -0.679, 10.392, 0.943, 0.466, 0.926, 7, SNOW)
    }
    // The paths at the rear of the park meet the two curved avenues.
    const pts = Array.from({ length: 24 }, (_, j) => [
      s * (15 + 26 * Math.sin(j * 0.061)),
      -18.551 + 52 * (1 - Math.cos(j * 0.072))
    ])
    path(b, pts, 3.26, -0.503, 0xa4acbf, 0x8490ab)
    for (let j = 0; j < pts.length; j += 3) {
      const [x, z] = pts[j]
      parkLamp(b, x + s * 2, -0.527, z, 0.89)
      bench(b, x - s * 2.8, -0.589, z, -s * (2.561 - j * 0.055), 1.06)
    }
    const grove = []
    for (let j = 0; j < 30; j++) {
      const z = b.r() * 55 - 18.51,
        x = s * (22 + b.r() * 33)
      if (z > 17 && z < 35 && Math.abs(x) < 31) continue
      const scale = 0.687 + b.r() * 1.051
      if (pts.some(([u, v]) => Math.hypot(u - x, v - z) < 3.6 + scale)) continue
      if (grove.some(([u, v, size]) => Math.hypot(x - u, z - v) < 1.56 * (scale + size))) continue
      grove.push([x, z, scale])
      fir(b, x, -0.612, z, scale, true, j % 3 ? 0 : 1)
    }
    // Coloured lights on the high branches, outside the flight of the ball.
    const strand = (t) => [
      s * (9.879 + 6.79 * t),
      3.282 + 0.826 * t - 1.211 * Math.sin(t * Math.PI),
      -14.741 - t * 1.983
    ]
    for (let i = 0; i < 17; i++) {
      const p = strand(i / 17)
      b.beam(0x3d4561, p, strand((i + 1) / 17), 0.034)
      b.round(i % 2 ? 0xffcb67 : 0xfefcea, p[0], p[1] - 0.079, p[2], 0.09, 0.121, 0.093, 6, 4, GLOW)
    }
    for (const t of [0, 1]) {
      const [x, y, z] = strand(t)
      b.tower(0x1e3656, x, y * 0.5 - 0.21, z, 0.054, 0.081, y + 0.518, 8)
    }
  }
  path(
    b,
    [
      [0, 9.54],
      [0, 46.723],
      [0, 62.365]
    ],
    4.21,
    -0.531,
    0x9faac6
  )
  for (let i = -4; i < 5; i++) {
    const x = i * 5.364
    if (i) fir(b, x, -0.631, 36.229 + b.r() * 4.131, 0.819 + b.r() * 1.116, true, 1)
  }
  // Fjord-facing side: warm lights, distant snowy ridges and the old neighbourhood.
  frost(b, root, animate)
  mountains(b, true)
  suburbs(b, { snow: true, night: true, dist: 53, y: -0.648 })
  drive(b, root, animate, [-89, -26.024], [89, -26.024], 4.913, 0x81ba36, 'bus', 0.64, 0.243, 0.788)
}

function frost(b, root, animate) {
  const blue = 0x025997,
    gold = 0xffc858,
    pine = 0x2e505a,
    tile = 0x9daac2
  // A sweep of lit ice and the small wood stands in the lower park.
  const x = 17.649,
    z = 25.774,
    ice = b.at(x, -0.554, z)
  ice.turn(
    0x6487a7,
    0,
    0,
    0,
    [
      [-0.37, 10.486, 6.351],
      [0.14, 10.188, 6.16],
      [0.16, 9.87, 5.974, 0xe5f2fa],
      [0.16, 0, 0, 0x8bbdda]
    ],
    42
  )
  for (let i = 0; i < 62; i++) {
    const a = b.r() * TAU,
      d = 0.73 * Math.sqrt(b.r())
    const t = ice.at(d * 10 * Math.cos(a), 0.166, d * 5.92 * Math.sin(a), b.r() * TAU)
    t.plane(0xc9faff, 0, 0.001, 0, 0.636 + b.r() * 1.637, 0.021)
    t.plane(0xaedaf0, 0, 0.003, 0.161, 0.873, 0.029)
  }
  for (let j = 0; j < 36; j++) {
    if (j === 17 || j === 18 || j === 32) continue
    const v = (a) => [10.19 * Math.cos((a * TAU) / 36), 0.716, 6.13 * Math.sin((a * TAU) / 36)]
    const p = v(j),
      q = v(j + 1)
    ice.tower(0x533c3e, p[0], 0.387, p[2], 0.064, 0.084, 0.831, 6, WOOD)
    ice.beam(0xbd5444, p, q, 0.127)
    ice.beam(0xe5e2d4, [p[0], 0.48, p[2]], [q[0], 0.48, q[2]], 0.389, 0.112)
    if (j % 4 === 1) {
      ice.tower(slate, p[0], 1.997, p[2], 0.046, 0.11, 4.267, 8)
      ice.tower(slate, p[0], 3.932, p[2], 0.335, 0.193, 0.32, 8)
      ice.round(0xffd782, p[0], 4.237, p[2], 0.248, 0.369, 0.248, 8, 5, GLOW)
      ice.tower(slate, p[0], 4.642, p[2], 0.046, 0.379, 0.294, 8)
    }
  }
  for (let k = 0; k < 5; k++) {
    const cap = [blue, gold, 0xbc2d37, 0x147e71, 0xe8709a][k]
    const r = k % 2 === 0 ? 0.785 : 0.522
    moving(
      b,
      root,
      animate,
      (g) => {
        const skater = g.at(0, 0.076, 0, 0, 0.95)
        friend(skater, { kind: k, coat: cap, winter: true, cap, wave: true })
        for (const s of both) {
          g.block(slate, s * 0.13, 0.061, 0.048, 0.041, 0.12, 0.381)
          g.block(0xe2e4f0, s * 0.13, 0.042, 0.053, 0.044, 0.036, 0.478)
        }
        g.beam(gold, [0, 0.559, -0.113], [0.189, 0.461, -0.679], 0.096)
      },
      (g, t) => {
        const a = t * (k % 2 ? 0.419 : 0.347) + k * 1.259
        g.position.set(x + 9.924 * r * Math.cos(a), -0.381, z + 5.999 * r * Math.sin(a))
        g.rotation.set(
          0,
          Math.atan2(-9.924 * Math.sin(a), 5.999 * Math.cos(a)),
          0.147 + 0.093 * Math.sin(a * 6),
          'YXZ'
        )
      }
    )
  }
  // Warm-toned timber houses and projecting gables facing the city.
  street(
    b,
    [
      [-58, 42.55],
      [-25, 42.55],
      [12, 43.122],
      [54, 43.122]
    ],
    3.89,
    -0.499,
    true,
    true
  )
  for (let k = -4; k <= 4; k++) {
    if (k === 2 || k === -4) continue
    const p = b.at(k * 5.87, -0.613, 48.723, Math.PI, 0.931)
    const height = 4.618 + (k % 2 === 0 ? 1.744 : 0)
    const wood = b.pick([0xb24431, 0xbb6749, 0x9c2f26, 0xe6a949, 0xf1dbad, 0x37677e])
    p.block(wood, 0, height / 2, 0, 5.873, height, 6.823, WOOD)
    ridge(p.at(0, 0, 0, HALF), 6.873, 6.071, height, 2.216, snow, wood, true)
    for (let j = -6; j <= 6; j++)
      p.block(tint(wood, 0.694), j * 0.439, height / 2, 3.426, 0.044, height, 0.069)
    p.block(slate, 0, 1.17, 3.477, 1.191, 2.382, 0.106)
    for (const s of both) {
      p.block(cream, s * 2.807, height / 2, 3.444, 0.143, height, 0.081)
      for (let j = 0; j < Math.round(height / 2.16); j++)
        windowBay(p, s * 1.738, 1.296 + 2.091 * j, 3.442, 0.928, 1.121, (k + j) % 3 !== 0, 1)
      p.beam(cream, [s * 3.239, height, 3.591], [0, height + 2.213, 3.592], 0.182)
    }
    windowBay(p, 0, height + 0.632, 3.479, 0.783, 0.91, true, 1)
    p.block(0x644643, 1.527, height + 1.24, -1.388, 0.644, 2.44, 0.601)
    p.block(snow, 1.527, height + 2.46, -1.388, 0.758, 0.191, 0.702)
  }
  path(
    b,
    [
      [0, 22],
      [-8, 22],
      [-14, 24],
      [-18, 29],
      [-21, 38],
      [-21, 42]
    ],
    2.523,
    -0.476,
    tile
  )
  path(
    b,
    [
      [0, 23],
      [10, 26]
    ],
    2.24,
    -0.458,
    tile
  )
  path(
    b,
    [
      [18.71, 31.912],
      [16.72, 36.71],
      [15.969, 42.15]
    ],
    1.81,
    -0.461,
    tile
  )
  for (const d of both) {
    for (let i = 0; i < 6; i++) parkLamp(b, d * 2.72, -0.519, 14.795 + i * 4.767, 0.811)
    for (let k = 0; k < 4; k++) bench(b, d * 4.126, -0.559, 17.637 + k * 5.161, -d * HALF, 0.942)
    for (let i = 0; i < 6; i++) {
      const j = b.at(d * (4.31 + i * 1.56), -0.553, 14.219)
      j.stone(snow, 0, 0, 0, 0.849, 0.634, 0.847, 6, SNOW)
      if (i === 1 || i === 3) fir(j, 0, 0.074, 0, 0.91, true, 1)
    }
  }
  for (let j = 0; j < 3; j++) cafe(b, -25.485 + j * 0.638, 20.194 + j * 7.311, HALF - 0.138 * j)
  const tree = b.at(-13.621, -0.531, 30.111)
  fir(tree, 0, 0.034, 0, 2.007, true, 2)
  for (let j = 0; j < 92; j++) {
    const r = j / 92,
      a = r * TAU * 4.67,
      d = (1 - r) * 3.133
    tree.stone(
      j % 3 === 0 ? 0xdb3c2a : glow,
      Math.sin(a) * d,
      2.78 + r * 7.444,
      Math.cos(a) * d,
      0.113,
      0.143,
      0.113,
      6,
      GLOW
    )
  }
  for (let k = 0; k < 12; k++) {
    const g = tree.at(0, 0, 0, (k * TAU) / 12)
    const c = b.pick([0xe1322a, 0x1755cc, 0x008e72])
    g.block(c, 0, 0.419, 2.042, 0.837, 0.878, 0.716)
    g.block(gold, 0, 0.437, 2.042, 0.103, 0.892, 0.747)
    g.block(gold, 0, 0.437, 2.042, 0.867, 0.91, 0.127)
  }
  for (const s of both) {
    for (let j = 0; j < 3; j++)
      visitor(b, s * (17.062 + j * 0.733), -0.519, -10.261 + j * 0.891, s * 2.553, j, undefined, 0.944, {
        winter: true,
        cap: 0xc32e39
      })
    visitor(b, 5.231 * s, -0.588, -12.696, 0.514 * s, 0, blue, 1.113, { winter: true, cap: blue, wave: true })
    visitor(b, 3.49 * s, 0.641, -22.491, s * 0.434, 1, gold, 1.018, { winter: true, cap: 0xc63348 })
    for (let j = 0; j < 2; j++)
      visitor(b, -20.73 + j * 1.346, -0.463, 24.22 + s * 3.5, -1.14, j + 1, 0xff5347, 1.083, {
        cap: gold,
        winter: true
      })
  }
  pedestrian(
    b,
    root,
    animate,
    [
      [-15, -23.658],
      [-9, -22.11],
      [0.23, -21.042],
      [7.724, -22.33],
      [16, -23.448]
    ],
    0.664,
    { kind: 0, winter: true, cap: 0x0396a3, pack: true }
  )
  pedestrian(
    b,
    root,
    animate,
    [
      [0.756, 16.123],
      [0.132, 24.16],
      [-0.821, 39.129]
    ],
    -0.493,
    { kind: 2, winter: true, cap: 0xd93441, phase: 0.647, pack: true }
  )
}
