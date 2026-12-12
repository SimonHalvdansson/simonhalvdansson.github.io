import { both, HALF, WOOD, GLASS, GLOW, mix } from './model.js'
import { moving } from './traffic.js'
import { friend } from './crowd.js'
import { lifeRing } from './slussen.js'
const cream = 0xfff4dd,
  white = 0xfffcf2,
  navy = 0x102f50,
  port = 0xd93924,
  amber = 0xffae22,
  teak = 0xb77840,
  pale = 0xdbe8df,
  rope = 0x6f594a
// Each station defines a full rib at the waterline. Sheer and flare
// increase towards the bow. A separate upper edge closes the teak deck.
function hull(p, length, beam, h, color) {
  const ribs = [
    [-1, 0.54, 0.07],
    [-0.953, 0.81, 0.047],
    [-0.816, 0.946, 0.017],
    [-0.526, 1, 0],
    [0.172, 1, 0],
    [0.535, 0.916, 0.052],
    [0.755, 0.696, 0.152],
    [0.922, 0.34, 0.291],
    [1, 0.025, 0.429]
  ]
  const levels = [
    [-0.71, 0.69, 0.898, navy],
    [-0.03, 0.846, 0.956, color],
    [0.42, 0.946, 0.984, color],
    [0.57, 0.959, 0.992, cream],
    [0.897, 1, 1, color],
    [1, 1.01, 1, navy]
  ]
  const section = ([x, z, a], s, [y, k, d]) => [(x * length * d) / 2, (y + a) * h, (s * z * k * beam) / 2]
  for (const s of both) {
    for (let i = 1; i < ribs.length; i++) {
      const r = ribs[i - 1],
        f = ribs[i]
      for (let j = 1; j < levels.length; j++) {
        const a = levels[j - 1],
          b = levels[j]
        const u = section(r, s, a),
          v = section(f, s, a),
          w = section(f, s, b),
          x = section(r, s, b)
        if (s > 0) p.quad(b[3], u, v, w, x)
        else p.quad(b[3], v, u, x, w)
      }
      const top = levels.at(-1)
      if (s > 0)
        p.quad(teak, section(r, 1, top), section(f, 1, top), section(f, -1, top), section(r, -1, top), WOOD)
      p.beam(cream, section(r, s, top), section(f, s, top), 0.044)
    }
    const r = s < 0 ? ribs[0] : ribs.at(-1)
    for (let j = 1; j < levels.length; j++) {
      const a = levels[j - 1],
        b = levels[j]
      p.quad(b[3], section(r, s, a), section(r, -s, a), section(r, -s, b), section(r, s, b))
    }
  }
}
function rails(p, x0, x1, y, z, n = 8, h = 0.318) {
  for (let i = 0; i <= n; i++) p.block(cream, mix(x0, x1, i / n), y + h * 0.493, z, 0.035, h, 0.035)
  p.block(teak, (x0 + x1) / 2, y + h, z, x1 - x0 + 0.06, 0.041, 0.049)
  p.block(pale, (x0 + x1) / 2, y + h * 0.489, z, x1 - x0, 0.021, 0.02)
}
function flag(p, s = 0.727) {
  const g = p.at(0, 0, 0, 0, s)
  const point = (u, v) => [-u, v - 0.032 * u, 0.105 * Math.sin(u * 6.368) + 0.03 * v]
  for (let i = 0; i < 14; i++) {
    const x = i / 14,
      w = (i + 1) / 14
    for (const [a, b] of [
      [0, 0.253],
      [0.253, 0.375],
      [0.375, 0.627]
    ]) {
      const col = i === 4 || i === 5 || (a > 0 && b < 0.627) ? 0xffd22c : 0x1070c7
      g.quad(col, point(w, a), point(x, a), point(x, b), point(w, b))
    }
  }
}
function ferry(g, accent = amber) {
  hull(g, 6.8, 2.047, 0.55, navy)
  const deck = g.at(-0.289, 0.55, 0)
  deck.block(cream, 0, 0.137, 0, 5.141, 0.278, 1.607)
  deck.block(0x326180, 0, 0.529, 0, 5.086, 0.583, 1.539, GLASS)
  deck.block(cream, 0, 0.791, 0, 5.262, 0.111, 1.639)
  deck.block(cream, 0, 0.848, 0, 5.456, 0.122, 1.788)
  deck.block(navy, 0, 0.942, 0, 5.467, 0.076, 1.847)
  deck.block(teak, 0, 0.995, 0, 5.37, 0.07, 1.736, WOOD)
  for (const s of both) {
    for (let k = -6; k <= 6; k++) {
      const x = k * 0.418
      deck.block(cream, x, 0.496, s * 0.786, k % 3 ? 0.075 : 0.12, 0.529, 0.066)
      if (k < 6) deck.pane(k % 3 ? 0x7392a2 : 0xffe09f, x + 0.21, 0.548, s * 0.774, 0.289, 0.247, GLASS)
    }
    for (let j = -2; j <= 2; j++) deck.block(cream, s * 2.55, 0.491, j * 0.383, 0.054, 0.611, 0.061)
    deck.block(cream, -0.101, 0.206, s * 0.789, 0.078, 0.241, 0.102)
    deck.block(0xf9dc8a, 0.612, 0.292, s * 0.836, 1.654, 0.036, 0.048)
    rails(deck, -2.573, 2.513, 1.047, s * 0.832, 13)
    rails(deck.at(s * 2.568, 0, 0, s * HALF), -0.8, 0.803, 1.047, 0, 4)
    for (let j = -1; j <= 1; j++) lifeRing(g, j * 1.983 - 0.086, 0.571, 1.015 * s, 0.176)
    lifeRing(deck, -1.894, 1.294, 0.895 * s, 0.164)
    // Open aft deck with slatted benches and passengers.
    for (let j = 0; j < 3; j++) {
      const x = -1.993 + j * 0.472
      deck.block(teak, x, 1.15, s * 0.454, 0.293, 0.093, 0.54, WOOD)
      deck.block(rope, x - 0.146, 1.19, s * 0.454, 0.057, 0.282, 0.542)
      deck.block(navy, x, 1.097, s * 0.454, 0.051, 0.147, 0.237)
      if (j !== 1)
        friend(deck.at(x, 1.11, s * 0.441, HALF - 0.613 * s, 0.399), {
          kind: j + (s > 0 ? 0 : 1),
          sit: true,
          cap: j === 0 ? navy : 0
        })
    }
    deck.block(0xffc43a, 0.029, 1.17, s * 0.537, 0.967, 0.319, 0.267)
    deck.block(white, 0.029, 1.355, s * 0.537, 1.047, 0.088, 0.301)
  }
  // Pilot house with wraparound glass and a brass searchlight.
  const cabin = deck.at(1.442, 1.024, 0)
  cabin.block(cream, 0, 0.257, 0, 1.413, 0.534, 1.207)
  cabin.block(0x1e4665, 0, 0.659, 0, 1.422, 0.419, 1.236, GLASS)
  cabin.block(cream, 0, 0.891, 0, 1.655, 0.119, 1.435)
  cabin.block(navy, 0, 0.974, 0, 1.726, 0.067, 1.493)
  for (const s of both) {
    cabin.block(s > 0 ? port : 0x00e593, 0.111, 0.982, s * 0.729, 0.169, 0.144, 0.104, GLOW)
    for (let j = -2; j <= 2; j++) {
      cabin.block(white, j * 0.34, 0.644, s * 0.611, 0.048, 0.466, 0.084)
      cabin.block(white, s * 0.711, 0.644, j * 0.293, 0.061, 0.437, 0.044)
    }
    rails(cabin, -0.566, 0.56, 1.004, s * 0.674, 4, 0.158)
  }
  cabin.tower(navy, 0.478, 1.102, 0, 0.078, 0.092, 0.192, 7)
  cabin.round(amber, 0.478, 1.201, 0, 0.151, 0.126, 0.119, 9, 6)
  cabin.round(0xfffaca, 0.594, 1.213, 0, 0.066, 0.103, 0.103, 8, 5, GLOW)
  const mast = deck.at(0.304, 1.016, 0)
  mast.tower(white, 0, 0.927, 0, 0.028, 0.057, 1.845, 8)
  mast.block(cream, 0, 1.438, 0, 0.063, 0.064, 0.715)
  mast.tower(amber, 0, 1.867, 0, 0.043, 0.071, 0.111, 8)
  mast.block(white, 0, 1.712, 0, 0.461, 0.088, 0.106)
  for (const s of both) mast.beam(pale, [0, 1.43, 0.291 * s], [-0.457, 0.31, s * 0.764], 0.015)
  deck.turn(
    accent,
    -0.451,
    1.041,
    0,
    [
      [0, 0.319],
      [0.089, 0.316, 0.316, navy],
      [0.761, 0.256],
      [0.819, 0.264, 0.264, cream],
      [1.043, 0.263, 0.263, navy],
      [1.043, 0, 0, 0x0e1a25]
    ],
    14
  )
  deck.tower(teak, -2.597, 1.647, 0, 0.027, 0.038, 1.376, 8)
  flag(deck.at(-2.633, 1.646, 0), 0.948)
  for (let j = 0; j < 2; j++) g.tower(navy, 2.823, 0.835, 0.175 - 0.35 * j, 0.085, 0.055, 0.318, 8)
  g.beam(rope, [2.81, 0.916, 0], [3.418, 0.787, 0], 0.059)
}

// Panels are cut from a bowed surface with a reinforced hem and head.
function sail(p, s, shade, trim, w, h, y) {
  const point = (t, u) => [
    s * (0.059 + u * (1 - t) * w),
    y + t * h + (1 - t) * u * (s > 0 ? -0.272 : -0.042),
    (1 - t) * (0.368 * Math.sin(Math.PI * u) + u * (s > 0 ? 0.039 : 0.368)) + 0.065 * Math.sin(t * 3.142)
  ]
  for (let j = 0; j < 12; j++) {
    const a = j / 12,
      d = (j + 1) / 12
    for (let i = 0; i < 9; i++) {
      const u = i / 9,
        v = (i + 1) / 9
      const col = j > 9 || j === 2 ? trim : j === 1 || j === 3 ? shade : cream
      const q = point(a, u),
        r = point(a, v),
        b = point(d, u),
        f = point(d, v)
      if (j < 11) {
        if (s < 0) p.quad(col, r, q, b, f)
        else p.quad(col, q, r, f, b)
      } else if (s < 0) p.tri(col, r, q, f)
      else p.tri(col, q, r, f)
    }
    p.beam(shade, point(a, 1), point(d, 1), 0.019)
    if (j % 2 === 0 && j > 3) p.beam(pale, point(a, 0.69), point(a, 1), 0.019)
  }
  p.beam(s < 0 ? teak : rope, point(0, 0), point(0, 1), s < 0 ? 0.064 : 0.028)
  p.beam(rope, point(0, 1), [1.735 * s, 0.516, 0], 0.021)
}
function sloop(p, col) {
  hull(p, 3.872, 1.362, 0.381, col)
  // Raised deckhouse, companionway, cockpit coaming and tiller.
  p.block(cream, 0.176, 0.457, 0, 1.714, 0.191, 0.944)
  p.block(navy, 0.18, 0.54, 0, 1.227, 0.184, 0.826, GLASS)
  p.block(cream, 0.17, 0.64, 0, 1.34, 0.104, 0.876)
  p.block(teak, -0.132, 0.702, 0, 0.349, 0.041, 0.492)
  p.block(rope, -1.195, 0.38, 0, 0.918, 0.05, 0.719)
  for (const s of both) {
    p.block(cream, 0.21, 0.545, s * 0.413, 0.058, 0.167, 0.065)
    p.block(cream, -1.178, 0.463, s * 0.381, 1.098, 0.174, 0.128)
    for (let i = -1; i < 2; i++) p.block(cream, i * 1.393, 0.548, s * 0.511, 0.033, 0.311, 0.033)
    p.beam(pale, [-1.398, 0.687, s * 0.502], [1.39, 0.687, s * 0.502], 0.019)
    p.beam(pale, [1.394, 0.692, s * 0.509], [1.917, 0.555, 0], 0.02)
    p.beam(rope, [0, 3.092, 0], [0.007, 0.585, s * 0.62], 0.016)
    lifeRing(p, -0.99, 0.458, 0.69 * s, 0.133)
  }
  p.beam(teak, [-1.669, 0.451, 0], [-1.17, 0.703, 0.135], 0.036)
  friend(p.at(-1.172, 0.433, -0.08, 0.857, 0.546), { kind: 0, coat: amber, sit: true, cap: 0x337f9d })
  p.tower(teak, 0, 2.309, 0, 0.027, 0.052, 3.842, 10)
  p.beam(pale, [0, 4.021, 0], [-1.798, 0.416, 0], 0.019)
  p.beam(pale, [0, 3.657, 0], [1.914, 0.542, 0], 0.019)
  p.tri(col, [0, 3.931, 0], [0, 4.24, 0], [-0.629, 4.078, 0.041])
  sail(p, -1, 0xffedbf, col, 1.573, 2.936, 1.027)
  sail(p, 1, 0xfff5d2, col, 1.437, 2.556, 0.951)
}

function wake(p, r, w) {
  // Broken streaks of foam follow the beam, leaving the reflections visible.
  for (const s of both) {
    for (let k = 0; k < 31; k++) {
      const a = p.r(),
        x = r * (0.776 - 2.34 * a),
        d = 0.087 + 0.469 * p.r()
      const z = s * w * (0.768 + Math.sin(a * 1.942) * 0.493 + 0.691 * a * p.r())
      const c = p.pick([0x6cc4dd, 0xfff7d9, 0xabe5eb, 0x9bd4df])
      p.quad(
        c,
        [x - d, 0.033, z + 0.021],
        [x, 0.024, z + 0.04],
        [x + d, 0.011, z - 0.057],
        [x, 0.021, z - 0.029]
      )
    }
  }
}

export function shipping(b, root, animate, land) {
  const route = (x, z, w, d, period, s, kind, col, offset = 0) => {
    const main = kind === 'ferry'
    const vessel = moving(
      b,
      root,
      animate,
      (p) => {
        if (main) ferry(p, col)
        else sloop(p, col)
        wake(p, main ? 3.14 : 1.826, main ? 0.994 : 0.673)
      },
      (g, t) => {
        const a = t * ((Math.PI * 2) / period) + offset
        g.position.set(x + w * Math.sin(a), -0.569 + 0.029 * Math.cos(1.935 * t + x), z + d * Math.cos(a))
        g.rotation.set(
          0.044 * Math.sin(1.387 * t + z) + (main ? 0 : 0.082),
          Math.atan2(d * Math.sin(a), w * Math.cos(a)),
          0.018 * Math.sin(t * 1.7 + x),
          'YXZ'
        )
      }
    )
    vessel.scale.setScalar(s)
  }
  if (land === 'stockholm') {
    route(-9.91, -15.424, 7.03, 1.436, 44, 0.946, 'ferry', amber, 0.024)
    route(9.36, 19.917, 12.21, 2.847, 54, 1.046, 'ferry', 0xf44f32, 2.926)
    route(14.716, -13.699, 7.241, 2.517, 49, 1.098, 'sloop', 0xf15338, -0.1)
    route(-15.466, 14.893, 5.911, 3.711, 41, 0.967, 'sloop', 0x1571a4, 0.184)
  } else {
    route(19.218, 6.291, 3.422, 4.372, 29, 0.894, 'sloop', 0xff9a15, -0.412)
    route(-4.606, 21.146, 10.535, 4.421, 45, 1.074, 'sloop', 0xef6744, 0.041)
  }
}
