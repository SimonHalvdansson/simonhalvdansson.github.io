import { visitor, pedestrian } from './crowd.js'
import { TAU } from './kit.js'
import { GRASS, PAVE, WOOD, GLASS, SLATE, HALF, both, tint } from './model.js'
import { campusBlock, glassHall, panels, ventilate, suburbs, ridge } from './architecture.js'
import { windowBay, tenement, awning, cafe } from './stad.js'
import { street, path, bench, parkLamp, broadleaf, bushes, fence } from './gardens.js'
import { cycleRack, drive, car, paint, moving } from './traffic.js'
const ecru = 0xffe2ad,
  roof = 0x434755,
  pale = 0xf7eed9,
  teal = 0x105278,
  ink = 0x2a303f
function row(g, w, n, h = 3) {
  const step = 2.387,
    d = 5.363,
    top = h * step + 0.382
  g.block(0xb19a81, 0, 0.296, 0, w + 0.14, 0.603, d + 0.17)
  g.block(ecru, 0, top / 2 + 0.128, 0, w, top - 0.255, d)
  g.block(roof, 0, top, 0, w + 0.512, 0.26, d + 0.451, SLATE)
  ridge(g, w + 0.162, d + 0.105, top + 0.152, 0.648, roof, ecru)
  for (const i of both) {
    const t = g.at(0, 0, 0, i > 0 ? 0 : Math.PI)
    for (let k = 0; k < n; k++) {
      const x = ((k + 0.5 - n / 2) * w) / n,
        p = t.at(x, 0, d / 2)
      if (k % 3 === 0) p.block(0x3d3938, -w / (2 * n) + 0.06, top * 0.5, 0.119, 0.084, top, 0.118)
      for (let j = 0; j < h; j++) {
        const q = p.at(0, j * step + 1.602, 0.043)
        const w0 = (w / n) * 0.648
        q.block(0xc7ad8e, 0, 0, 0, w0 + 0.211, 1.488, 0.058)
        q.pane(0xfff3d9, 0, 0.024, 0.038, w0 + 0.123, 1.42)
        q.pane(p.pick([0x4d6878, 0x4b636b, 0x314553, 0x506473]), 0, 0.012, 0.062, w0, 1.287, GLASS)
        for (const s of both) q.pane(pale, w0 * 0.156 * s, 0, 0.078, 0.065, 1.34)
        q.pane(pale, 0, 0.392, 0.081, w0, 0.059)
        if (k % 3 !== 1) q.pane(0xdbe2db, 0, 0.176, 0.081, w0, 0.253)
        q.block(0xfff4d4, 0, -0.681, 0.08, w0 + 0.192, 0.053, 0.266)
        if (k % 3 !== 0) {
          const x1 = -w / (2 * n)
          q.pane(0xc6c1ac, x1, -0.098, 0.059, 0.21, 1.051)
          q.tri(0x664d34, [x1 - 0.128, 0.439, 0.067], [x1 + 0.128, 0.439, 0.067], [x1, 0.665, 0.067])
        }
      }
    }
    ventilate(g, w * 0.213 * i, top + 0.69, 0.22, 2)
  }
  return top
}
function aula(g) {
  const h = row(g, 14.728, 6, 3)
  for (const s of both) {
    const end = g.at(s * 6.415, 0, -5.016)
    end.block(ecru, 0, 3.719, 0, 1.871, 7.437, 12.141)
    end.block(roof, 0, 7.516, 0, 2.215, 0.19, 12.254)
    const w = end.at(0, 0, 0, HALF * s)
    for (let j = -2; j <= 2; j++)
      for (let i = 0; i < 3; i++) windowBay(w, j * 2.14, 1.49 + i * 2.23, 1.024, 1.166, 1.343, false, 1, pale)
  }
  const a = g.at(0, 0, -5.153)
  a.block(ecru, 0, 4.792, 0, 11.41, 9.584, 11.66)
  const pt = (k, z, u = 0) => [(k - 7) * 0.86, 9.397 + 1.444 * Math.cos(((k - 7) / 7) * HALF) + u, z]
  for (let j = 0; j < 14; j++) {
    a.quad(roof, pt(j, 6.168), pt(j + 1, 6.168), pt(j + 1, -6.147), pt(j, -6.147), SLATE)
    a.beam(0x3e3645, pt(j, 6.21), pt(j + 1, 6.21), 0.147)
    a.beam(0x35313a, pt(j, -6.185), pt(j, 6.187), 0.059)
    for (const s of both) {
      const z = 5.916 * s
      a.quad(ecru, [pt(j, z)[0], 8.044, z], [pt(j + 1, z)[0], 8.044, z], pt(j + 1, z), pt(j, z))
    }
  }
  for (const s of both) {
    const side = a.at(s * 5.736, 0, 0, s * HALF)
    for (let k = -9; k <= 9; k++) {
      side.block(pale, k * 0.591, 8.508, 0.03, 0.096, 1.962, 0.294)
      side.pane(0x608097, k * 0.591 + 0.258, 8.516, 0.021, 0.442, 1.537, GLASS)
    }
  }
  a.sign('G U L L M A R S P L A N', 0, 9.113, 6.052, 8.527, 0.833, '#4d3a31')
  a.block(0xa39070, 0, 8.046, 6.03, 1.116, 1.166, 0.126)
  a.pane(0x1f4251, 0, 8.134, 6.112, 0.973, 1.1)
  // Double front doors, clerestory and shallow canopy.
  const door = g.at(0, 0, 2.901)
  door.block(ecru, 0, 1.758, 0, 6.726, 3.411, 0.246)
  door.block(0x5e3926, 0, 1.387, 0.149, 4.225, 2.723, 0.32)
  for (const i of both) {
    const w = door.at(0.986 * i, 0, 0.328)
    w.pane(0x325977, 0, 1.412, 0.03, 1.834, 2.36, GLASS)
    w.pane(0xe89a42, 0.064, 1.234, 0.06, 0.097, 2.305)
    w.block(0xd8ba67, -0.722 * i, 1.111, 0.088, 0.064, 0.744, 0.072)
    door.block(0x87694d, i * 2.55, 1.565, 1.918, 0.129, 3.13, 0.119)
  }
  door.block(roof, 0, 3.063, 1.087, 6.645, 0.199, 2.451)
  door.block(teal, 0, 3.552, 2.225, 6.453, 0.853, 0.131)
  door.sign('Värmdö gymnasium', 0, 3.594, 2.306, 6.221, 0.79, '#fff9ee', null, 777)
  for (let i = 0; i < 4; i++)
    door.block(0xdec7a6, 0, 0.043 + i * 0.068, 2.599 - 0.34 * i, 6.655, 0.092, 0.631)
}
function schoolCorner(g) {
  const h = 9.29
  g.block(ecru, 0, h * 0.5, 0, 6.343, h, 7.215)
  g.block(roof, 0, h, 0, 6.639, 0.245, 7.406)
  g.block(0x25283b, 0, h + 0.16, 0, 6.367, 0.116, 7.135)
  g.sign('VÄRMDÖ', 0, 7.449, 3.677, 5.372, 1.624, '#373331', null, 887, 0.96)
  g.sign('GYMNASIUM', 0, 6.166, 3.677, 5.44, 1.015, '#373331', null, 800, 0.931)
  const crest = g.at(0, 3.831, 3.736)
  crest.block(teal, 0, 0.131, 0, 2.193, 2.209, 0.133)
  crest.round(teal, 0, -0.832, 0, 1.099, 0.987, 0.063, 12, 6)
  for (const s of both) {
    crest.tri(pale, [s * 0.047, -0.637, 0.086], [s * 0.918, -0.637, 0.086], [s * 0.387, 0.706, 0.086])
    crest.block(pale, 0.39 * s, 0.754, 0.076, 0.429, 0.115, 0.091)
    if (s === 1) crest.block(0xf0e9ce, 0, -0.907, 0.102, 1.732, 0.121, 0.099)
    const wing = g.at(0, 0, 0, s * HALF)
    wing.block(0xc96f4f, 0, 5.561, 3.193, 6.181, 5.042, 0.207)
    for (let j = 0; j < 5; j++) {
      const x = (j - 2) * 1.023
      windowBay(wing, x, 5.569, 3.301, 0.726, 4.114, j === 1, 2, pale)
      wing.block(teal, x, 4.989, 3.398, 0.867, 0.852, 0.106)
    }
  }
  g.tower(0xc3cad6, 1.382, h + 2.507, 0, 0.047, 0.08, 5.12, 8)
  g.block(0x155698, 0.133, h + 4.095, 0, 2.521, 1.611, 0.04)
  g.block(0xffce2a, 0.133, h + 4.185, 0, 2.531, 0.263, 0.067)
  g.block(0xffce2a, 0.579, h + 4.095, 0, 0.236, 1.625, 0.077)
}
function modular(p, n) {
  for (let j = 0; j < n; j++) {
    const g = p.at((j - (n - 1) / 2) * 2.441, 0, 0)
    g.block(j % 2 ? 0x93a9b4 : 0xabc0c7, 0, 2.336, 0, 2.443, 4.695, 5.736, SLATE)
    for (const s of both) {
      const a = g.at(0, 0, 0, s > 0 ? 0 : Math.PI)
      for (let k = 0; k < 2; k++) {
        windowBay(a, 0, 1.458 + k * 2.23, 2.896, 1.743, 1.193, a.r() < 0.176, 1, pale)
        a.block(roof, 1.193, 1.18 + k * 2.231, 2.921, 0.075, 2.361, 0.153)
        a.block(0x52616f, 0, 0.341 + k * 2.23, 2.92, 2.431, 0.086, 0.099)
      }
    }
    g.block(0xd0d7d4, 0, 4.791, 0, 2.404, 0.277, 5.843)
    g.block(0x78848b, 1.07, 4.987, 0, 0.081, 0.168, 6.026)
  }
}
function arena(b, root, animate) {
  const x = -37.198,
    z = -62.244,
    r = 12.129,
    g = b.at(x, -0.64, z, -0.312)
  g.tower(0xc6cdd6, 0, 1.419, 0, r * 1.161, r * 1.219, 2.903, 36)
  g.tower(ink, 0, 3.006, 0, r * 1.111, r * 1.15, 0.579, 36)
  const shape = []
  for (let j = -4; j <= 16; j++) {
    const t = (j * Math.PI) / 32
    shape.push([7.894 + Math.sin(t) * r, Math.cos(t) * r])
  }
  g.turn(0xf7f7ec, 0, 0, 0, shape, 56)
  g.tower(0x456388, 0, 6.118, 0, r * 1.014, r * 1.012, 1.118, 44, GLASS)
  for (let j = 0; j < 56; j++) {
    const t = g.at(0, 0, 0, (TAU * j) / 56)
    t.block(0xdde5ef, 0, 6.157, r * 1.017, 0.103, 1.184, 0.167)
    for (let k = 1; k < shape.length; k++) {
      const [h, q] = shape[k],
        [y, v] = shape[k - 1]
      if (!(j % 2)) t.beam(0xc1cbd5, [0, y, v], [0, h, q], 0.058)
      if (k % 4 === 0) t.beam(0xc0cbd4, [0, h, q], [q * Math.sin(TAU / 56), h, q * Math.cos(TAU / 56)], 0.071)
    }
  }
  const track = (j) => [-r * 0.246, 7.896 + r * 0.994 * Math.sin(j), r * 0.994 * Math.cos(j)]
  for (const s of both)
    for (let k = 0; k < 19; k++) {
      const at = (i) => {
        const t = track(i * 0.094 - 0.151)
        t[0] += s * 0.48
        return t
      }
      g.beam(0x535a61, at(k), at(k + 1), 0.237)
    }
  moving(
    b,
    root,
    animate,
    (t) => {
      t.round(0xf3f2f1, 0, 0, 0, 0.752, 0.798, 0.759, 12, 6)
      t.tower(0x3c699d, 0, 0.037, 0, 0.736, 0.741, 0.526, 14, GLASS)
    },
    (obj, t) => {
      const q = 0.57 + 0.601 * Math.sin(t * 0.158)
      const a = g.pt(-r * 0.246, 7.896 + (r + 0.664) * Math.sin(q), (r + 0.657) * Math.cos(q))
      obj.position.set(...a)
    }
  )
}
function playground(b, root, animate) {
  const g = b.at(0, -0.557, 0)
  // The schoolyard and the slightly raised five-a-side pitch behind it.
  g.plane(0xc5ac8a, -1.448, -0.033, -22.27, 35.18, 13.335, PAVE)
  for (const s of both) {
    const y = -0.02
    cycleRack(g, 8.244 * s, y, -18.11, 9, s * 0.044, 0.94)
    for (let j = 0; j < 4; j++) {
      const dx = s * (7.448 + j * 2.155)
      g.block(0x87493a, dx, 0.182, -21.382, 1.871, 0.439, 1.432, WOOD)
      bushes(g, dx, 0.399, -21.378, 0.59, j % 3 ? 'amber' : 'maple', 6)
    }
    const table = g.at(9.789 * s, 0, -3.1, -s * 0.686)
    for (const i of both) {
      table.block(0x26434b, 0.913 * i, 0.399, 0, 0.132, 0.811, 1.227)
      table.block(0x127181, 0.828 * i, 0.843, 0, 1.638, 0.115, 1.881)
      table.plane(0xd0e3ce, 0.815 * i, 0.908, 0, 1.586, 0.037)
      table.plane(0xd0e3ce, 0, 0.908, i * 0.904, 3.241, 0.055)
    }
    table.block(0xebeddb, 0, 1.024, 0, 0.041, 0.201, 2.081)
    for (const i of both) {
      table.round(0xfb481a, i * 0.764, 0.944, 0.367 * i, 0.139, 0.039, 0.162)
      table.block(0xb16d37, i * 0.791, 0.927, 0.579 * i, 0.083, 0.05, 0.241)
    }
    table.round(0xffd928, 1.29, 0.983, -0.55, 0.071)
    // School colours on the thin poster columns.
    const p = g.at(s * 9.49, 0, 5.671, -s * 0.782)
    p.tower(0x214459, 0, 1.906, 0, 0.034, 0.068, 3.863, 8)
    p.block(0xef9437, 0, 3.756, 0, 1.499, 0.064, 0.09)
    p.block(teal, 0, 2.453, 0, 1.346, 2.479, 0.071)
    p.block(0xfdbc37, 0, 1.284, 0.038, 1.377, 0.172, 0.112)
    p.sign('VGY', 0, 3.074, 0.048, 1.251, 0.598)
    p.sign('SPORT', 0, 2.493, 0.058, 1.191, 0.437, '#ffdb96')
    p.sign('01', 0, 1.906, 0.051, 1.357, 0.76)
  }
  g.block(0x59883c, 0, 0.022, 18.791, 20.733, 0.144, 9.321, GRASS)
  for (let j = -4; j <= 4; j++)
    g.plane(j % 2 ? 0x559937 : 0x6fa942, j * 2.187, 0.119, 18.791, 2.172, 8.822, GRASS)
  for (const s of both) {
    g.plane(0xf3efdb, 0, 0.144, 18.79 + s * 4.216, 18.88, 0.089)
    for (const x of [0, s * 9.44]) g.plane(0xf6f1de, x, 0.145, 18.79, 0.079, 8.51)
    const t = g.at(9.451 * s, 0.161, 18.791, -s * HALF)
    for (const k of both) {
      t.block(0xf8efe4, k * 1.421, 0.936, 0, 0.089, 1.868, 0.086)
      t.beam(0xf8efe4, [k * 1.421, 1.863, 0], [k * 1.421, 0, -0.766], 0.062)
    }
    t.block(0xfaf0db, 0, 1.858, 0, 2.931, 0.101, 0.109)
    for (let k = 0; k <= 12; k++)
      t.beam(0xefefec, [k * 0.234 - 1.407, 1.846, -0.022], [k * 0.234 - 1.407, 0.072, -0.762], 0.023)
    fence(
      g,
      [-10.386, 0.076, 18.79 + s * 4.728],
      [10.34, 0.076, 18.79 + s * 4.728],
      1.84,
      0x365a47,
      0.037,
      1.22
    )
  }
  for (let k = 0; k < 32; k++) {
    const r = (t) => [1.758 * Math.sin((t * TAU) / 32), 0.155, 18.791 + 1.758 * Math.cos((t * TAU) / 32)]
    g.beam(0xfff5cc, r(k), r(k + 1), 0.046, 0.079)
  }
  // A neighbourhood kickabout beyond the fence.
  for (const s of both) {
    visitor(g, s * 7.821, 0.174, 18.797, -s * HALF, s > 0 ? 1 : 2, s > 0 ? 0xffd539 : 0x2cbc94, 1.096, {
      cap: 0x284e81
    })
    visitor(
      g,
      s * 3.871,
      0.163,
      18.791 + 1.624 * s,
      -s * 1.996,
      s > 0 ? 2 : 0,
      s > 0 ? 0x1795a4 : 0xf18913,
      1.264
    )
    visitor(
      g,
      s * 1.671,
      0.17,
      18.791 - 2.356 * s,
      -s * 0.762,
      s > 0 ? 1 : 3,
      s > 0 ? 0x1795a4 : 0xf18913,
      1.128
    )
    visitor(g, 9.662 * s, 0.02, -12.22, 2.697 * s, 2, s > 0 ? 0xff7322 : 0x259d83, 1.039, { pack: true })
  }
  moving(
    b,
    root,
    animate,
    (p) => {
      p.round(pale, 0, 0, 0, 0.238, 0.238, 0.238, 10, 6)
      for (let k = 0; k < 5; k++)
        p.at(0, 0, 0, (k * TAU) / 5).stone(ink, 0, 0.065, 0.205, 0.093, 0.093, 0.078, 6)
      p.stone(ink, 0, -0.217, 0, 0.125, 0.037, 0.125, 7)
    },
    (o, t) => {
      const m = t * 0.576,
        j = m % 1,
        u = j * 2 - 1
      const x = 3.386 * u * (Math.floor(m) % 2 ? -1 : 1)
      o.position.set(
        x,
        -0.162 + Math.max(0, 1 - u * u) * (0.429 + Math.sin(t * 1.813) * 0.191),
        18.791 + x * 0.42
      )
      o.rotation.z = -x * 4.1
    }
  )
}
function transit(b, root, animate) {
  const g = b.at(-42.6, -0.652, -1.241, HALF)
  g.block(0xa3978e, 0, 1.916, 0, 113, 1.057, 7.753)
  for (let j = -6; j <= 6; j++) g.block(0x97898c, j * 8.83, 0.995, 0, 1.259, 2.361, 4.663, PAVE)
  for (let j = 0; j < 2; j++) {
    const v = g.at(0, 0, j * 3.193 - 1.512)
    for (const s of both) v.block(0x2e394c, 0, 2.509, s * 0.644, 112, 0.118, 0.086)
    for (let j = 0; j < 109; j++) v.block(0x594843, j * 1.029 - 55.511, 2.451, 0, 0.25, 0.064, 1.837, WOOD)
  }
  for (const s of both)
    fence(g, [-56, 2.42, s * 3.707], [56, 2.419, s * 3.707], 0.937, 0x425661, 0.047, 2.436)
  g.block(0x978678, -8, 2.19, 4.835, 19.595, 0.56, 3.373)
  glassHall(g, -8, 2.423, 5.308, 13.354, 2.341, 2.016, 0x40708c, 0x367296)
  g.block(0xe6eae6, -8, 4.962, 4.715, 20.856, 0.312, 4.183)
  g.block(teal, -8, 4.876, 2.576, 9.98, 1.077, 0.304)
  g.at(-8, 4.878, 2.398, Math.PI).sign('Gullmarsplan', 0, 0, 0, 9.513, 1.063)
  drive(b, root, animate, [-44.112, 55], [-44.112, -60], 8.266, 0x3d82bf, 'train', 0.919, 0.436, 1.948)
  drive(b, root, animate, [-41.19, -49], [-41.19, 58], 6.109, 0x358ca7, 'train', 0.91, 0.623, 1.948)
  for (let j = -3; j < 4; j++)
    tenement(b.at(j * 9.45, -0.598, -47.769, 0.054), 9.02, 7.831, 5 + (j % 2), {
      detail: 0,
      c: b.pick([0xd37c57, 0xf1be87, 0xedbd78, 0xc48d68]),
      cap: 0xb04e35
    })
}
export function school(b, root, animate) {
  b.plane(0x939f41, 0, -0.683, 0, 268, 268, GRASS)
  aula(b.at(0.787, -0.581, -26.793, -0.017))
  schoolCorner(b.at(-12.711, -0.63, -24.344, 0.052))
  glassHall(b, -8.022, -0.619, -24.58, 3.72, 3.773, 2.978, 0x28516d, ink)
  row(b.at(-27.463, -0.615, -25.806, 0.075), 22.664, 10, 3)
  row(b.at(21.492, -0.635, -21.417, 0.217), 21.632, 8, 3)
  row(b.at(30.89, -0.64, -1.248, 1.39), 19.873, 7, 2)
  modular(b.at(-22.692, -0.552, 2.86, -HALF), 11)
  modular(b.at(-16.51, -0.63, 20.516), 4)
  modular(b.at(-3.021, -0.636, 28.215), 9)
  campusBlock(b.at(0, -0.647, 51.376), 35.004, 18.587, 4, { c: 0xf6efcf, entry: true, detail: 0, cap: roof })
  panels(b, 0, 6.706, 51.427, 21, 14, 1.019)
  street(
    b,
    [
      [-33.23, -17],
      [-34.813, 52]
    ],
    5.218,
    -0.621
  )
  street(
    b,
    [
      [-98, 35.175],
      [50, 35.175]
    ],
    4.616,
    -0.575
  )
  street(
    b,
    [
      [-84, -40.179],
      [-19, -39.773],
      [46, -39.531]
    ],
    4.747,
    -0.577
  )
  for (let j = 0; j < 7; j++) {
    const t = b.at(23.318, -0.621, j * 3.42 - 9.35)
    t.block(0x986d53, 0, 0.119, 0, 1.261, 0.264, 2.715, WOOD)
    bushes(t, 0, 0.273, -0.64, 0.516, 'park')
    bushes(t, 0, 0.276, 0.645, 0.472, 'amber')
    parkLamp(t, 1.042, 0, 0, 0.791)
  }
  path(
    b,
    [
      [28.035, 34.464],
      [26.801, 18.561],
      [26.18, -12.251],
      [27, -19.128]
    ],
    2.09,
    -0.56
  )
  path(
    b,
    [
      [-15.181, 12.58],
      [-19.32, 14.71],
      [-27.811, 16.72],
      [-34.29, 19.38]
    ],
    1.857,
    -0.535
  )
  path(
    b,
    [
      [-33.23, -17],
      [-33.64, -21.42]
    ],
    3.01,
    -0.542
  )
  path(
    b,
    [
      [-34, -17],
      [-22.648, -17.518],
      [-14.37, -18.286]
    ],
    1.873,
    -0.547
  )
  b.plane(0x8a817b, 0, -0.592, 38.661, 52.316, 5.082, PAVE)
  for (let i = 0; i < 21; i++)
    if (i % 6 !== 2) car(b, (i - 10) * 2.373, -0.501, 39.834, HALF, b.pick(paint), 0.998)
  for (const s of both) {
    path(
      b,
      [
        [s * 10, -15.117],
        [s * 10, -21.735]
      ],
      2.11,
      -0.48
    )
    for (let j = 0; j < 8; j++) {
      parkLamp(b, s * 14.325, -0.565, j * 3.88 - 12.21, 0.887)
    }
    // Stagger the outer avenue between the courtside trees, leaving
    // gaps over the footpath and around the lights.
    for (let j = 0; j < 5; j++)
      broadleaf(
        b,
        s * (18.69 + b.r() * 0.81),
        -0.625,
        j * 5.653 - 11.71,
        0.83 + b.r() * 0.27,
        j % 2 ? 'maple' : 'amber',
        1
      )
    path(
      b,
      [
        [s * 11, 11.04],
        [s * 15.641, 12.36],
        [s * 16.49, 24.036],
        [s * 23.36, 28.03],
        [s * 27.329, 35.412]
      ],
      1.988,
      -0.526
    )
    broadleaf(b, s * 6.02, -0.576, -19.797, 1.18, s === 1 ? 'amber' : 'maple', 2)
    bushes(b, 8.81 * s, -0.52, 9.593, 0.924, 'amber')
  }
  for (let j = 0; j < 65; j++) {
    const x = 34.186 + b.r() * 37.277,
      z = b.r() * 78.61 - 49.796
    const shade = b.pick(['lime', 'amber', 'maple', 'park'])
    if (x < 43 && Math.abs(z + 40.02) > 3.616 && Math.abs(z - 15) > 3.027)
      broadleaf(b, x, -0.626, z, 0.816 + b.r() * 1.63, shade, j % 3 ? 0 : 1)
  }
  for (let j = 0; j < 11; j++)
    broadleaf(b, -28.641, -0.634, -19.019 + j * 4.88, 0.943 + b.r() * 0.249, j % 4 ? 'amber' : 'maple', j % 2)
  playground(b, root, animate)
  arena(b, root, animate)
  transit(b, root, animate)
  gullmarsplan(b, root, animate)
  drive(b, root, animate, [-67, 34.191], [62, 34.191], 6.56, 0xe64732, 'bus', 0.817, 0.37, -0.465)
  suburbs(b, { dist: 66, y: -0.67, school: true })
}

function gullmarsplan(b, root, animate) {
  // A run of yellow and russet apartment blocks behind the raised platforms,
  // then the edge of the square with its bus stops and outdoor café tables.
  const stone = [0xf5d597, 0xc98a5a, 0xf6d8ad, 0xf8b368, 0xe69c65]
  street(
    b,
    [
      [-53.4, -40.1],
      [-53.4, -14.58],
      [-53.1, 11.17],
      [-53.1, 36.12],
      [-53.1, 68]
    ],
    4.426,
    -0.594
  )
  street(
    b,
    [
      [47.716, -62],
      [47.716, -9.516],
      [47.216, 19.27],
      [46.217, 45.537]
    ],
    4.642,
    -0.589
  )
  street(
    b,
    [
      [31.311, 15.623],
      [45.521, 15.299],
      [71.185, 14.714]
    ],
    3.612,
    -0.572
  )
  // Tree-lined turning court at the school entrance.
  b.oval(0x827a7b, 30.919, -0.558, 15.556, 4.691, 4.348, 23, PAVE)
  b.oval(0x656477, 31.121, -0.534, 15.571, 3.683, 3.476, 22)
  b.oval(0xb2a08c, 31.151, -0.498, 15.517, 1.501, 1.482, 18, PAVE)
  for (let j = -3; j < 4; j++) b.plane(0xfbf3d9, 42.763, -0.492, 15.172 + 0.393 * j, 1.383, 0.21)
  broadleaf(b, 31.144, -0.464, 15.524, 1.097, 'maple', 1)
  for (let j = 0; j < 6; j++)
    bushes(b, 31.114 + Math.cos(j) * 0.87, -0.49, 15.561 + Math.sin(j) * 0.87, 0.429, 'amber')
  for (let j = 0; j < 5; j++) {
    const t = b.at(29 + j * 3.684, -0.633, 26.257 + (j % 2) * 3.374)
    parkLamp(t, 0, 0.013, -0.48, 0.752)
    broadleaf(t, -1.171, 0, 1.437, 1.006 + t.r() * 0.484, j % 2 ? 'park' : 'amber', 0)
    if (j % 2 === 0) bench(t, 1.611, 0.04, 0.59, Math.PI, 0.845)
  }
  street(
    b,
    [
      [-53, -46.965],
      [-53, -39.774],
      [-78.72, -39.772]
    ],
    4.216,
    -0.569
  )
  path(
    b,
    [
      [7.689, -30.27],
      [7.739, -35.19],
      [13.266, -39.95]
    ],
    2.17,
    -0.549
  )
  path(
    b,
    [
      [33.498, -24.478],
      [38.343, -29.687],
      [46.219, -29.687]
    ],
    1.821,
    -0.596
  )
  path(
    b,
    [
      [26.911, 24.189],
      [34.271, 25.175],
      [42.476, 27.977],
      [46.216, 29.271]
    ],
    1.871,
    -0.561
  )
  b.plane(0xafa39a, -54.66, -0.648, -3.773, 14.913, 68.748, PAVE)
  b.plane(0xb2a194, -35.5, -0.623, 10.91, 11.33, 18.392, PAVE)
  for (let j = -3; j < 4; j++) {
    const z = j * 10.241
    const p = b.at(-61.7, -0.591, z, HALF)
    tenement(p, 10.136, 7.376, 4 + ((j + 3) % 3), {
      shop: true,
      c: stone[(j + 4) % 5],
      detail: j === 1 ? 1 : 0,
      cap: 0x6e4841
    })
    if (j === 1 || j === -2) {
      awning(p, 0.531, 2.494, 3.782, 6.145, j === 1 ? 0x2b806e : 0xc03923, 1.163)
      cafe(p.at(0, 0.086, 5.037), 2, 0xd04424)
    }
    parkLamp(p, -4.287, 0.017, 5.473, 1.053)
    if (j % 2 === 0) broadleaf(p, 3.439, 0.019, 5.28, 1.216, 'amber', 1)
    if (j >= -2 && j < 3) {
      const u = b.at(57.734, -0.598, z - 2.167 + (j === 2 ? 5.13 : 0), -HALF)
      tenement(u, 9.309, 9.144, (j % 2) + 6, { detail: 0, c: b.pick(stone), cap: roof })
      broadleaf(u, 3.87, 0.011, 6.269, 1.187, 'maple', 1)
      bench(u, 1.436, 0.007, 6.479, 0.091, 1.089)
    }
  }
  for (const s of both) {
    const stop = b.at(-35.914, -0.496, s * 9.214)
    stop.block(0x9fa6ae, 0, 0.064, 0, 2.121, 0.144, 8.744)
    for (const j of both) stop.block(ink, -0.811, 1.287, j * 2.67, 0.099, 2.568, 0.106)
    stop.block(teal, -0.13, 2.597, 0, 1.934, 0.141, 5.85)
    stop.block(0x7496a4, -0.809, 1.247, 0, 0.063, 2.47, 5.297, GLASS)
    bench(stop, -0.08, 0.141, 0, HALF, 1.074)
    stop.block(ink, 0.581, 1.658, 3.435, 0.07, 3.191, 0.08)
    stop.block(0x2776ac, 0.604, 3.068, 3.441, 0.092, 1.028, 1.074)
    stop.at(0.667, 3.097, 3.411, HALF).sign('SL', 0, 0, 0, 1.025, 0.731)
    for (let i = 0; i < 8; i++) stop.plane(0xf6edd6, 2.595 + i * 0.397, 0.017, -0.823, 0.241, 1.681)
    for (let i = 0; i < 3; i++)
      visitor(stop, 0.743, 0.146, -1.391 + i * 1.356, 1.406, i, undefined, 0.831, { pack: true })
    const p = b.at(s * 28.37, -0.586, 45.324, -s * 0.077)
    campusBlock(p, 18.054, 7.116, 4, { ribbon: true, c: 0xf2ccac, entry: true, detail: 0 })
    for (let j = 0; j < 5; j++) {
      broadleaf(p, -7.675 + j * 3.957, 0.031, -5.595, 1.013 + b.r() * 0.317, 'maple', 0)
      bushes(p, -7.671 + j * 3.957, 0.04, -5.426, 0.81, 'amber')
    }
  }
  // Wayfinding around the station entrance.
  const T = b.at(-34.01, -0.609, 3.216, 0.661)
  T.tower(ink, 0, 1.936, 0, 0.096, 0.117, 4.251, 8)
  T.round(pale, 0, 4.163, 0, 1.019, 1.019, 0.15, 18, 8)
  T.block(0x1768aa, 0, 4.568, 0.157, 1.286, 0.271, 0.031)
  T.block(0x1768aa, 0, 4.018, 0.157, 0.341, 1.217, 0.038)
  T.block(ink, 0, 2.352, 0, 4.012, 0.803, 0.133)
  T.sign('Gullmarsplan', 0, 2.345, 0.079, 3.862, 0.655)
  for (let j = 0; j < 9; j++) {
    const x = -27.43 + j * 7.107
    broadleaf(b, x, -0.589, -34.121 + b.r() * 2.21, 1.167 + b.r() * 0.607, j % 2 ? 'amber' : 'maple', 1)
    if (j % 2) parkLamp(b, x, -0.599, -36.239, 1.129)
  }
  visitor(b, -4.32, -0.508, -18.189, -0.31, 0, 0x124a9f, 1.026, { wave: true })
  visitor(b, -5.317, -0.513, -17.242, 2.045, 2, 0xd5581c, 0.967, { pack: true })
  pedestrian(
    b,
    root,
    animate,
    [
      [-14.06, -16.21],
      [-5.888, -16.216],
      [1.41, -16.487],
      [8.94, -16.702]
    ],
    -0.52,
    { kind: 1, pack: true, phase: 0.574 }
  )
  pedestrian(
    b,
    root,
    animate,
    [
      [26.238, -11.161],
      [26.818, 11.745]
    ],
    -0.546,
    { kind: 2, pack: true, phase: 0.245 }
  )
  drive(b, root, animate, [-52.484, -39.732], [-52.482, 63.917], 4.429, 0xd54d31, 'bus', 0.84, 0.399, -0.524)
  drive(b, root, animate, [46.817, -58], [46.577, 32.57], 4.229, 0x2b7db5, 'car', 0.913, 0.199, -0.511)
}
