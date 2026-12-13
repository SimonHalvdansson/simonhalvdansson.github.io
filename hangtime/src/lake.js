import { visitor, pedestrian, friend } from './crowd.js'
import { TAU } from './kit.js'
import { GLOW, GRASS, BRICK, PAVE, WOOD, GLASS, HALF, both, tint } from './model.js'
import { ridge } from './architecture.js'
import { windowBay, awning, cafe } from './stad.js'
import {
  lawn,
  outline,
  bank,
  street,
  path,
  bench,
  parkLamp,
  broadleaf,
  bushes,
  fence,
  fir,
  reeds,
  mountains
} from './gardens.js'
import { cycleRack, car, paint, moving } from './traffic.js'
import { timberDock } from './slussen.js'
const cream = 0xffebc8,
  falu = 0xc72e24,
  teal = 0x24617a,
  sienna = 0x9b633f,
  wood = 0xbd7443,
  ink = 0x22364b,
  foliage = 0x538a31
const palette = [0xffe3aa, 0xa82824, 0xe4ac4e, 0x903f37, 0xb84a38, 0xffdfbb, 0xdda05b, 0xdc5234, 0x73918a]
export function villa(p, c, detail = 1) {
  const w = 6.423,
    h = 3.256,
    d = 5.983,
    cap = p.pick([0x2a3a49, 0x89382a, 0xbc4f2e, 0x44404a])
  p.block(0x736157, 0, 0.351, 0, w + 0.058, 0.734, d + 0.039, PAVE)
  p.block(c, 0, h * 0.5 + 0.356, 0, w, h - 0.411, d, WOOD)
  const t = p.at(0, 0, 0, HALF)
  ridge(t, d + 0.41, w + 0.158, h, 2.037, cap, c)
  p.block(0x814337, -1.314, 4.442, -1.492, 0.644, 2.312, 0.672, BRICK)
  p.block(0x2b2d38, -1.314, 5.654, -1.492, 0.821, 0.182, 0.879)
  for (const s of both) {
    const g = p.at(0, 0, 0, s > 0 ? 0 : Math.PI)
    g.beam(cream, [-3.357, 3.237, 3.369], [0, 5.311, 3.369], 0.157)
    g.beam(cream, [3.357, 3.237, 3.369], [0, 5.311, 3.369], 0.157)
    g.block(cream, 0, 3.124, 3.049, w, 0.162, 0.211)
    if (detail) {
      for (let i = -9; i <= 9; i++) g.block(tint(c, 0.837), i * 0.325, 1.891, 3.014, 0.036, 2.349, 0.079)
    }
    for (const i of both) {
      g.block(cream, i * 3.159, 1.889, 3.002, 0.187, 2.623, 0.171)
      windowBay(g, 2.131 * i, 1.947, 3.084, 1.122, 1.311, p.r() > 0.21, detail, cream)
      if (detail) {
        g.block(cream, i * 2.11, 1.191, 3.334, 1.41, 0.246, 0.457, WOOD)
        for (let k = 0; k < 7; k++)
          g.stone(
            g.pick([0x44813a, 0xff3658, 0xffabc4, 0xe4c738]),
            i * 2.11 + (k - 3) * 0.162,
            1.365,
            3.354,
            0.158,
            0.153,
            0.164,
            5
          )
      }
    }
    windowBay(g, 0, 3.926, 3.335, 0.898, 0.849, true, detail, cream)
    g.block(cream, 0, 1.594, 3.096, 1.344, 2.181, 0.21)
    g.block(ink, 0, 1.573, 3.207, 1.127, 2.034, 0.157)
    g.pane(0xffce6a, 0, 1.947, 3.306, 0.818, 0.727, GLOW)
    if (detail && s === 1) {
      for (let j = 0; j < 4; j++)
        g.block(wood, 0, 0.082 + j * 0.148, 4.985 - j * 0.297, 1.929, 0.153, 0.53, WOOD)
      g.block(wood, 0, 0.415, 3.673, 5.786, 0.264, 1.367, WOOD)
      for (const i of both) {
        g.block(cream, 2.764 * i, 1.729, 4.265, 0.117, 2.404, 0.119)
        g.block(cream, 1.072 * i, 1.729, 4.265, 0.107, 2.41, 0.103)
        g.block(cream, i * 1.921, 1.343, 4.256, 1.786, 0.081, 0.114)
        for (let j = 0; j < 8; j++) g.block(cream, i * (1.189 + j * 0.218), 0.916, 4.261, 0.056, 0.778, 0.067)
      }
      g.block(cap, 0, 2.959, 3.826, 6.114, 0.176, 1.579)
    }
    const side = p.at(0, 0, 0, HALF * s)
    for (const i of both) windowBay(side, i * 1.274, 1.847, 3.239, 1.385, 1.492, p.r() > 0.34, detail, cream)
  }
}
function boatshed(p) {
  p.block(falu, 0, 1.458, 0, 5.856, 3.119, 3.986, WOOD)
  ridge(p, 6.221, 4.321, 3.051, 1.309, ink, falu)
  for (let j = -7; j <= 7; j++) p.block(0x9c2319, j * 0.381, 1.443, 2.012, 0.049, 3.006, 0.078)
  for (const s of both) {
    p.block(cream, s * 2.88, 1.511, 2.02, 0.173, 3.061, 0.158)
    windowBay(p, s * 1.679, 1.643, 2.074, 1.379, 1.419, true, 2, cream)
    p.tower(0xffffff, s * 1.765, 0.381, 2.556, 0.269, 0.219, 0.57, 9)
    bushes(p, s * 1.777, 0.673, 2.543, 0.37, 'park', 5)
  }
  p.block(cream, 0, 1.111, 2.112, 1.466, 2.359, 0.224)
  p.block(teal, 0, 1.096, 2.251, 1.256, 2.174, 0.185)
  p.pane(0xffc151, 0, 1.631, 2.362, 0.816, 0.756, GLOW)
  awning(p, 0, 2.861, 2.13, 5.984, 0xf79629, 0.846)
  p.block(teal, 0, 3.641, 2.277, 4.386, 0.987, 0.174)
  p.sign('GLASS', 0, 3.641, 2.397, 4.131, 0.921, '#ffefc1', null, 900, 0.955)
  const cone = p.at(3.921, 0, 2.024)
  cone.tower(0xef9947, 0, 0.833, 0, 0.407, 0.065, 1.641, 11)
  for (let i = 0; i < 3; i++)
    cone.round(
      [0xe77999, 0xf9dd99, 0xffedd4][i],
      0.106 * Math.cos(i * 3),
      1.741 + 0.289 * i,
      0,
      0.437 - i * 0.042,
      0.377,
      0.447 - i * 0.043
    )
  cone.stone(0xfa2537, 0.056, 2.682, 0, 0.117, 0.136, 0.131, 7)
}
function boat(p, c, s = 1) {
  const g = p.at(0, 0, 0, 0, s)
  g.turn(
    c,
    0,
    0,
    0,
    [
      [-0.176, 1.216, 0.441],
      [0.184, 1.893, 0.776],
      [0.273, 1.981, 0.88, cream],
      [0.305, 1.75, 0.72, sienna],
      [0.306, 0, 0, ink]
    ],
    16
  )
  for (let j = -1; j <= 1; j++) g.block(0xdcad63, j * 0.911, 0.322, 0, 0.276, 0.084, 1.196, WOOD)
  g.block(0x223348, -1.784, 0.285, 0, 0.422, 0.577, 0.396)
  for (const i of both) g.beam(cream, [i * 1.353, 0.373, -0.497], [i * 1.137, 0.378, 0.595], 0.076)
}
function marina(p) {
  timberDock(p, 20.348, 1.804)
  for (const s of both)
    for (let j = -3; j <= 3; j++) {
      const q = p.at(j * 2.589, 0, 2.631 * s, HALF + s * 0.11)
      q.block(0x955831, 0, -0.13, 1.143, 4.18, 0.226, 0.221)
      boat(q, p.pick([0x064c74, 0xd04220, 0x2b7c70, cream]), 0.762)
    }
}
function kayak(g, c) {
  g.turn(
    c,
    0,
    0,
    0,
    [
      [-0.21, 1.776, 0.284],
      [0.041, 2.356, 0.446],
      [0.192, 2.2, 0.361],
      [0.272, 1.2, 0.339],
      [0.272, 0]
    ],
    16
  )
  g.oval(ink, 0, 0.28, 0, 0.689, 0.302, 12)
  g.round(0xeeb65a, 0, 0.451, 0, 0.273, 0.386, 0.284)
  g.round(0xff643d, 0, 0.658, 0, 0.33, 0.316, 0.362, 10, 6)
  g.round(0xde8e40, 0.082, 1.083, 0, 0.326, 0.301, 0.291)
  for (const s of both) {
    g.round(cream, 0.226, 0.982, 0.137 * s, 0.206, 0.097, 0.134)
    g.stone(ink, 0.34, 1.13, 0.142 * s, 0.062)
    g.tower(0xf39934, 0.008, 1.354, 0.173 * s, 0.017, 0.147, 0.312, 5)
  }
  g.round(ink, 0.472, 1.042, 0, 0.071, 0.058, 0.066)
  g.tower(teal, 0.047, 1.289, 0, 0.214, 0.301, 0.092, 12)
  g.beam(cream, [0.471, 0.132, 1.25], [0.184, 1.314, -1.25], 0.048)
  g.round(0xe67226, 0.47, 0.132, 1.237, 0.154, 0.067, 0.279)
  g.round(0xe67226, 0.186, 1.312, -1.244, 0.154, 0.067, 0.279)
}
function gravel(b, pts, d) {
  const path = outline(pts, 3)
  lawn(b, d, 0.012, path, [], GRASS)
  bank(b, path, 0.012, 0xb9945e, d)
}
// A single planting plan covers the gardens, islands and both shores.
// Reserve the houses and roads before filling gaps with smaller trees.
function woodland(b) {
  const occupied = [],
    roads = []
  const reserve = (x, z, radius) => occupied.push({ x, z, radius })
  function road(points, width) {
    for (let i = 1; i < points.length; i++) {
      const [x, z] = points[i - 1]
      const dx = points[i][0] - x,
        dz = points[i][1] - z
      roads.push({ x, z, dx, dz, width })
    }
    return points
  }
  function plant(x, z, scale, type = 'fir', detail = 1, y = 0.04) {
    const radius = scale * (type === 'fir' ? 1.53 : !detail ? 1.5 : type === 'birch' ? 2.22 : 2.77)
    for (const site of occupied)
      if ((x - site.x) ** 2 + (z - site.z) ** 2 < (radius + site.radius) ** 2) return
    for (const path of roads) {
      const { dx, dz, width } = path
      const u = x - path.x,
        v = z - path.z
      const t = Math.max(0, Math.min(1, (u * dx + v * dz) / (dx * dx + dz * dz)))
      if (Math.hypot(u - t * dx, v - t * dz) < width / 2 + 0.56) return
    }
    reserve(x, z, radius)
    if (type === 'fir') fir(b, x, y, z, scale, false, detail)
    else broadleaf(b, x, y, z, scale, type, detail)
  }
  return { reserve, road, plant }
}
export function drevviken(b, root, animate) {
  const trees = woodland(b)
  const coast = outline(
    [
      [-37, -46],
      [-30, -39],
      [-29, -31],
      [-24, -26],
      [-19, -21],
      [-11, -19],
      [-1, -20],
      [8, -18],
      [16, -14],
      [18, -5],
      [22, -2],
      [26, -7],
      [33, -8],
      [40, -4],
      [58, -6],
      [101, -11],
      [118, -64],
      [70, -98],
      [-33, -102]
    ],
    3
  )
  const outer = outline(
    [
      [-83, -61],
      [-54, -37],
      [-45, -27],
      [-48, -16],
      [-32, -7],
      [-26, 7],
      [-36, 19],
      [-34, 36],
      [-9, 44],
      [26, 39],
      [38, 26],
      [68, 28],
      [88, 54],
      [27, 80],
      [-76, 90],
      [-112, 17]
    ],
    3
  )
  const inside = (x, z, ring) => {
    let yes = false
    for (let j = 0, k = ring.length - 1; j < ring.length; k = j++) {
      const [a, d] = ring[j],
        [q, v] = ring[k]
      if (d > z !== v > z && x < a + ((q - a) * (z - d)) / (v - d)) yes = !yes
    }
    return yes
  }
  for (const edge of [coast, outer]) {
    lawn(b, foliage, 0.023, edge)
    bank(b, edge, 0.023, 0x705553, foliage)
  }
  const beach = outline(
    [
      [-26, -26],
      [-21, -21],
      [-15, -18.176],
      [-10, -17.33],
      [-4, -19.312],
      [4, -18.24],
      [10, -15.841],
      [15, -15.814],
      [13, -18.958],
      [4, -22.821],
      [-5, -24.482],
      [-11, -27.886],
      [-18, -28.713]
    ],
    4
  )
  lawn(b, 0xf5cd80, 0.065, beach, [], PAVE)
  bank(b, beach, 0.066, 0xce9d58, 0xf1c474)
  // Beach store and small clearings along the two arms of the bay.
  trees.reserve(-17.711, -25.321, 3.53)
  boatshed(b.at(-17.711, 0.093, -25.321, 0.23, 1.017))
  cafe(b.at(-11.986, 0.113, -22.115, 0.29, 0.909), 2, 0xe94839)
  const sign = b.at(-9.329, -0.278, -18.179, 0.253)
  for (const s of both) sign.block(0x875132, s * 2.26, 1.225, 0, 0.161, 2.821, 0.176, WOOD)
  sign.block(wood, 0, 1.957, 0, 5.321, 1.526, 0.187, WOOD)
  sign.block(0x144861, 0, 1.939, 0.092, 5.099, 1.277, 0.098)
  sign.sign('Kumlabadet', 0, 1.953, 0.148, 4.971, 1.08, '#fff9dc', null, 839)
  // Landing on the western jetty, bathing ladder and ring line.
  timberDock(b.at(-14.708, -0.198, -14.778, -1.736), 9.033, 1.938)
  timberDock(b.at(12.712, -0.161, -12.134, -1.271), 7.862, 1.657)
  marina(b.at(-32.647, -0.137, -21.14, -HALF - 0.087, 0.869))
  for (const s of both) {
    for (let j = 0; j < 4; j++) {
      const q = b.at(6.71 * s + j, 0.097, -20.726, 1.276 + 0.364 * j)
      q.plane(q.pick([0xf6755a, 0xfdc253, 0x0fb9ba, 0xee497b]), 0, 0.027 + j * 0.002, 0, 1.41, 0.588)
      for (const i of both) q.plane(cream, 0.58 * i, 0.039 + j * 0.002, 0, 0.057, 0.589)
    }
  }
  for (let j = 0; j < 34; j++) {
    const x = (j % 2 === 0 ? 1 : -1) * (10.78 + b.r() * 3.48),
      z = -15.43 + b.r() * 2.88
    if (j % 2 === 1 || Math.abs(x - 12.712) < 1.18) continue
    b.stone(b.pick([0x574143, 0x705555, 0x493744]), x, -0.712, z, 0.463, 0.522, 0.467)
  }
  for (let j = 0; j < 15; j++) {
    const x = -11.811 + j * 1.68,
      z = -11.43 + 0.53 * Math.sin((Math.PI * j) / 14)
    b.round(j % 2 ? 0xff7851 : 0xffd744, x, -0.504, z, 0.121, 0.113, 0.119, 8, 5)
    if (j)
      b.beam(
        cream,
        [x - 1.664, -0.518, -11.43 + 0.53 * Math.sin((Math.PI * (j - 1)) / 14)],
        [x, -0.518, z],
        0.025
      )
  }
  moving(
    b,
    root,
    animate,
    (p) => kayak(p, 0xff9323),
    (q, t) => {
      q.position.set(
        -16.668 - 2.186 * Math.sin(t * 0.143),
        -0.561 + 0.03 * Math.cos(t * 2),
        -0.7 + 6.016 * Math.cos(t * 0.143)
      )
      q.rotation.y = 0.23 + Math.sin(t * 0.143) * 1.757
      q.rotation.z = 0.026 * Math.cos(3 * t)
    }
  )
  for (let i = 0; i < 4; i++) {
    const z = 7.527 + i * 1.934
    moving(
      b,
      root,
      animate,
      (p) => boat(p, i % 2 ? 0xeb7a39 : teal, 0.921),
      (q, t) => {
        q.position.set(-23.414 + 0.28 * Math.sin(t * 0.6 + i), -0.548 + 0.036 * Math.sin(i + t * 1.8), z)
        q.rotation.y = 0.071 + 0.161 * Math.cos(i + t * 0.36)
      }
    )
  }
  timberDock(b.at(-21.458, -0.167, 10.42, HALF + 0.045), 9.11, 1.241)
  path(
    b,
    [
      [-18.55, -21.2],
      [-13.875, -29.133],
      [-4.327, -29.934],
      [6.834, -30.715],
      [16.348, -26.829],
      [19.426, -20.471],
      [19.476, -10.996]
    ],
    1.416,
    0.113,
    0xe8b879
  )
  path(
    b,
    [
      [-9.13, -20.081],
      [-4.37, -25.114],
      [-3.475, -31.44],
      [4.719, -37.984],
      [8.393, -44.54]
    ],
    1.346,
    0.119
  )
  street(
    b,
    trees.road(
      [
        [-29, -53.141],
        [-10.224, -48.179],
        [9.84, -46.832],
        [28.13, -35.112],
        [47.938, -32.926],
        [67.143, -41.39]
      ],
      3.856
    ),
    3.856,
    0.166
  )
  for (let i = 0; i < 7; i++) {
    const p = b.at(-15.654 + i * 10.986, 0.144, -59.646 + b.r() * 3.971)
    trees.reserve(p.x, p.z, 4)
    villa(p, p.pick(palette), 0)
    path(
      p,
      [
        [0, 2.563],
        [0, 9.793]
      ],
      1.416,
      0.042
    )
    if (i % 2 === 0) car(p, 4.61, 0.029, 4.697, HALF, p.pick(paint), 0.81)
  }
  const gardens = []
  for (const [x, z, a, s] of [
    [-21.11, -36.074, 0.37, 1.342],
    [-10.79, -37.249, -0.113, 1.465],
    [5.633, -37.716, 0.061, 1.132],
    [17.101, -31.649, -0.13, 1.349],
    [26.244, -21.666, -0.376, 1.281],
    [34.315, -20.183, -0.261, 1.191],
    [45, -16.66, 0.13, 1.11],
    [58.522, -16.691, 0.012, 1.316],
    [-48.198, 12.02, HALF, 1.33],
    [-63, -26, HALF, 1.35],
    [-17, 57, Math.PI, 1.432],
    [26, 54, 3.82, 1.241]
  ]) {
    const p = b.at(x, 0.054, z, a, s)
    villa(p, p.pick(palette), 1)
    fence(p, [-3.132, 0, 5.776], [-1.322, 0, 5.776], 0.833, cream, 0.065, 0.329)
    fence(p, [3.221, 0, 5.776], [1.33, 0, 5.776], 0.833, cream, 0.065, 0.361)
    bushes(p, -3.867, 0.026, 3, 0.826, 'park', 6)
    trees.reserve(x, z, 3.9 * s)
    gardens.push(p.at(5.13, 0, 1.89))
  }
  parkLamp(b, -14.066, 0.106, -23.326, 0.723)
  parkLamp(b, 2.018, 0.111, -23.913, 0.943)
  bench(b, 1.826, 0.136, -22.137, 0.137)
  cycleRack(b, -3.541, 0.141, -24.362, 5, -0.059)
  for (let j = 0; j < 37; j++) {
    const x = 13.744 + b.r() * 9.365,
      z = -14.52 + b.r() * 8.664
    b.stone(
      b.pick([0x917772, 0x564250, 0x664447, 0x85706d]),
      x,
      -0.464,
      z,
      1.723,
      0.311 + 1.071 * b.r(),
      1.193,
      7
    )
  }
  // Keep sightlines across the beach to the villas. The birches used to
  // share almost the same position as every spruce along this shore.
  for (const [x, z, h, type] of [
    [-24.7, -28.3, 1.68],
    [-20.1, -30.811, 1.07, 'birch'],
    [-12.6, -26.643, 1.098],
    [7.197, -25.251, 1.06, 'birch'],
    [13.439, -22.243, 1.492],
    [16.315, -16.248, 1.14, 'birch'],
    [17.437, -9.343, 1.914],
    [21.043, -5.16, 1.029],
    [-30.473, 7.331, 1.37, 'birch'],
    [-32.3, 12.947, 1.53]
  ]) {
    trees.plant(x, z, h, type, 2, 0.09)
    bushes(b, x - 0.919, 0.038, z + 0.87, 0.749, 'lime')
  }
  lakeside(b, root, animate, inside, outer, coast, trees)
  for (const p of gardens) trees.plant(p.x, p.z, 0.92 * p.scale)
  // The forest falls away to a lower treeline at the sun.
  for (let j = 0; j < 182; j++) {
    const x = (b.r() - 0.36) * 99,
      z = -27.762 - b.r() * 53.143
    if (!inside(x, z, coast)) continue
    if (j % 5 === 0 && Math.abs(x) > 19 && z < -33) trees.plant(x, z, 1.12 + b.r() * 0.768, 'birch', 0)
    else if (z < -61.827 || x > 26 || x < -25 || (z < -41.47 && z > -45.429))
      trees.plant(x, z, (Math.abs(x) > 6 ? 1.295 : 0.877) + b.r() * 1.253, 'fir', 0)
  }
  for (let j = 0; j < 97; j++) {
    const a = (j * TAU) / 97,
      x = Math.cos(a) * (53 + 12 * b.r()),
      z = Math.sin(a) * (55 + 7 * b.r())
    if (!inside(x, z, outer) || Math.abs(x + 54) < 2.85 || Math.abs(z - 51) < 5.67) continue
    trees.plant(x, z, 1.061 + b.r() * 1.372, 'fir', 0)
  }
  for (const [x, z] of [
    [14.52, -8],
    [-22, -19.116],
    [-28, 4],
    [-25, 8.217],
    [18.977, -3.667]
  ])
    reeds(b, x, z)
  for (const s of both) {
    timberDock(b.at(s * 10.963, -0.186, 8.731, -s * 0.127, 0.87), 5.439, 1.936)
    const q = b.at(s * 11.016, -0.112, 8.738, -s * 0.145)
    q.block(0x216a98, 0, 0.188, 0, 0.852, 0.398, 0.623)
    q.block(cream, 0, 0.426, 0, 0.932, 0.136, 0.696)
    q.tower(0x24babc, 0.819, 0.283, 0.035, 0.088, 0.123, 0.617, 12)
    q.tower(0x437976, 0.819, 0.627, 0.035, 0.071, 0.08, 0.095, 12)
    q.plane(s > 0 ? 0x69efde : 0xffc939, -1.041, 0.021, 0.081, 0.979, 1.461)
  }
  for (const [x, z, w, d] of [
    [28.537, 16.281, 6.451, 4.87],
    [-20.583, 31.773, 5.363, 3.41],
    [5.311, 34.881, 4.592, 2.816]
  ]) {
    const isle = b.at(x, 0, z)
    isle.turn(
      0x826660,
      0,
      0,
      0,
      [
        [-1.27, w, d],
        [-0.332, w * 0.941, d * 0.918],
        [0.212, w * 0.876, d * 0.718, 0x6f7940],
        [0.291, 0, 0, foliage]
      ],
      14
    )
    const count = w > 6 ? 4 : 3
    for (let j = 0; j < count; j++) {
      const a = (TAU * j) / count
      trees.plant(
        x + 0.56 * w * Math.sin(a),
        z + 0.49 * d * Math.cos(a),
        0.68 + 0.48 * b.r(),
        'fir',
        1,
        0.172
      )
      bushes(isle, 0.727 * w * Math.cos(a), 0.134, 0.598 * d * Math.sin(a), 0.71)
    }
  }
  for (let j = 0; j < 46; j++) {
    const a = (TAU * j) / 46,
      x = 47 * Math.sin(a),
      z = 47 * Math.cos(a)
    if (inside(x, z, outer) && Math.abs(x) > 6 && Math.abs(x + 40) > 5 && Math.abs(x - 39) > 6)
      trees.plant(x, z, 1.342 + b.r() * 0.603, j % 2 ? 'lime' : 'royal')
  }
  mountains(b)
}

// A second neighbourhood across the water. The end of the fairway runs
// between two long, rocky points with a sauna, boathouses and pontoons.
function lakeside(b, root, animate, inside, outer, coast, trees) {
  const rear = [
    [-67, -38],
    [-60, -27],
    [-54, -5],
    [-54, 21],
    [-50, 32],
    [-39, 45],
    [-27, 56],
    [-5, 63],
    [18, 63],
    [36, 54],
    [52, 44],
    [67, 52]
  ]
  street(b, trees.road(rear, 3.308), 3.308, 0.143)
  path(
    b,
    [
      [-39, -6],
      [-44, 5],
      [-42, 19],
      [-39, 33],
      [-36, 42],
      [-30, 46],
      [-14, 49],
      [10, 47],
      [28, 45],
      [39, 36],
      [60, 34]
    ],
    1.713,
    0.113,
    0xb49b72
  )
  const villas = [
    [-48, -11, HALF, 1.02],
    [-48, 26, 2.047, 1.04],
    [-38, 39, 2.514, 0.955],
    [-27, 49, 2.81, 0.932],
    [-5, 54, 3.22, 1.16],
    [5.241, 54, 3.33, 0.88],
    [15.216, 53.5, 3.36, 1.122],
    [36, 45, -2.76, 1],
    [44, 39, 3.319, 0.915],
    [54, 38, 3.21, 1.018],
    [67, 37, 3.03, 0.99],
    [-39, 56, 2.131, 1.166],
    [-27, 64, 2.89, 1.266],
    [9.945, 71, 3.12, 1.223],
    [26.93, 67, 2.87, 0.939]
  ]
  for (const [x, z, a, s] of villas) {
    const t = b.at(x, 0.041, z, a, s)
    trees.reserve(x, z, 3.9 * s)
    villa(t, t.pick(palette), 0)
    t.plane(0x91a548, 0, 0.025, 1.63, 8.986, 9.832, GRASS)
    t.plane(0xd1b67c, -0.034, 0.048, 4.837, 1.81, 3.79, PAVE)
    fence(t, [-4, 0.056, -2], [-4, 0.056, 5.634], 0.634, cream, 0.076, 1.179)
    for (let j = 0; j < 7; j++) bushes(t, 3.568, 0.042, 4.943 - j * 0.719, 0.512, 'royal', 3)
    if (t.r() < 0.5) car(t, -2.684, 0.076, 4.366, 0, t.pick(paint), 0.781)
  }
  const shed = (x, z, a, c, s = 0.94) => {
    trees.reserve(x, z, 3.11 * s)
    const t = b.at(x, -0.227, z, a, s)
    t.block(0x5f4640, 0, 0.119, 0.34, 5.515, 0.658, 4.979, WOOD)
    t.block(c, 0, 1.674, 0, 4.646, 2.626, 3.562, WOOD)
    ridge(t, 4.797, 3.924, 2.957, 1.196, ink, c)
    for (const j of both) {
      t.block(cream, 2.229 * j, 1.611, 1.799, 0.176, 2.64, 0.127)
      t.block(cream, 0.596 * j, 1.453, 1.849, 1.165, 2.051, 0.132)
      t.block(teal, 0.59 * j, 1.436, 1.931, 0.972, 1.836, 0.074)
      t.beam(cream, [0.167 * j, 0.576, 1.981], [0.998 * j, 2.291, 1.981], 0.077)
      windowBay(t, 1.716 * j, 1.895, 1.868, 0.67, 0.956, true, 1, cream)
    }
    t.tower(0xbcc3c9, 1.315, 4.023, -0.327, 0.151, 0.156, 1.962, 8)
    t.tower(ink, 1.315, 5.03, -0.327, 0.228, 0.222, 0.159, 8)
    timberDock(t.at(-0.36, 0.094, 5.513, HALF), 7.423, 1.391)
    boat(t.at(1.316, -0.31, 5.68, HALF), c, 0.978)
    visitor(t, -0.189, 0.172, 7.753, 0.676, 2, 0x158589, 0.846)
  }
  shed(-39.19, -9.269, 0.976, 0xb13429, 0.923)
  shed(-36.31, 23.05, 1.747, 0xeee7b3)
  shed(-12.937, 45.487, Math.PI, 0xad2e1c, 0.957)
  shed(39.887, 29.147, 3.009, 0x8e3326)
  shed(47.109, -7.1, 0.141, 0xb13a2e, 0.798)
  // Narrow gangways from the shore to the floating slips.
  for (const [x, z, d, right] of [
    [-29.648, -29.996, 4.82, 1],
    [-24.646, 5.94, 6.06, -1]
  ]) {
    const g = b.at(x, 0, z)
    const elev = (x) => 0.026 + 0.223 * ((x * right) / d)
    for (let j = 0; j < 22; j++) {
      const h = ((j - 10.5) * d) / 22
      g.block(j % 2 ? 0xa3643a : 0xb47845, h, elev(h), 0, d / 22 - 0.012, 0.149, 1.195, WOOD)
      if (j % 7 === 0)
        for (const s of both) g.block(0x654239, h, elev(h) + 0.226, s * 0.562, 0.092, 0.979, 0.087)
    }
    for (const s of both)
      g.beam(cream, [-d / 2, elev(-d / 2) + 0.672, 0.563 * s], [d / 2, elev(d / 2) + 0.672, 0.563 * s], 0.062)
  }
  path(
    b,
    [
      [-27.451, -29.99],
      [-23.84, -30.227],
      [-16.857, -29.49]
    ],
    1.318,
    0.168,
    0xc8af7a
  )
  // Small spur of weekend cabins farther down the eastern shore.
  path(
    b,
    [
      [14, -23],
      [25, -13],
      [32, -12],
      [48, -10],
      [62, -11],
      [79, -15]
    ],
    1.369,
    0.13
  )
  for (let k = 0; k < 3; k++) villa(b.at(71 + 8.51 * k, 0.051, -23.59, 0.242, 0.952), b.pick(palette), 0)
  for (const s of both)
    for (let j = 0; j < 48; j++) {
      const x = s > 0 ? 38 + b.r() * 47 : -66 + b.r() * 35,
        z = s > 0 ? -21 + b.r() * 29 : -21 + b.r() * 63
      const d = s > 0 ? coast : outer
      if (
        !inside(x, z, d) ||
        (s < 0 && (Math.abs(x + 54) < 3.42 || (x > -51 && x < -44))) ||
        (s > 0 && z < -9.11)
      )
        continue
      if (j % 4 === 1) trees.plant(x, z, 1.25 + b.r() * 1.236)
      else
        b.stone(
          b.pick([0x755355, 0x856966, 0x99766b]),
          x,
          -0.6,
          z,
          1.671 + b.r(),
          0.696 + b.r() * 1.326,
          1.56,
          7
        )
    }
  for (let j = 0; j < 51; j++) {
    const x = -35.614 + j * 1.871,
      z = 43.742 - Math.max(0, x) * 0.251 - 3.03 * Math.cos(j * 0.18)
    if (!inside(x, z, outer) || Math.abs(x + 13) < 4 || Math.abs(x - 38) < 4 || Math.abs(x + 35) < 4) continue
    if (j % 4 === 1) trees.plant(x, z, 1.12 + b.r() * 0.59, 'birch')
    else trees.plant(x, z, 1.34 + b.r() * 1.442)
    b.stone(0x725557, x, -0.366, z - 1.112, 1.416, 1.246, 1.197)
  }
  for (let k = 0; k < 3; k++) {
    const x = 8.617 + k * 1.506
    const v = b.at(x, 0.097, -18.483 - k * 0.032, -0.239, 0.87)
    const accent = [0xfa6a33, 0x1d9dab, 0xffb721][k]
    v.beam(wood, [-0.5, 0, 0.187], [0.5, 0.452, 0.187], 0.077)
    v.beam(wood, [0.52, 0.01, 0.19], [-0.493, 0.398, 0.19], 0.078)
    v.block(cream, -0.153, 0.349, 0.152, 0.611, 0.171, 0.812)
    v.beam(accent, [0.082, 0.332, 0.188], [0.498, 1.236, 0.188], 0.087, 0.81)
    friend(v.at(-0.158, 0.376, 0.197, -HALF, 0.723), { kind: k, sit: true, cap: accent })
  }
  visitor(b, -15.073, 0.127, -22.267, 0.186, 1, 0xe88216, 0.92)
  visitor(b, -16.371, 0.13, -22.418, 0.371, 2, 0x19647a, 0.921, { wave: true })
  visitor(b, -14.183, -0.115, -11.303, 1.557, 0, 0x2367a5, 0.828, { cap: 0x164e7e })
  visitor(b, 12.412, -0.071, -11.69, -1.273, 2, 0xf94536, 0.982, { wave: true })
  pedestrian(
    b,
    root,
    animate,
    [
      [-9.107, -19.705],
      [-3.13, -19.674],
      [0.837, -19.611],
      [6.439, -18.345]
    ],
    0.113,
    { kind: 3, coat: 0xdd2b46, phase: 0.634, cap: cream }
  )
  pedestrian(
    b,
    root,
    animate,
    [
      [-9.39, -28.993],
      [0.17, -30.019],
      [6.198, -29.994],
      [12.437, -28.435]
    ],
    0.111,
    { kind: 0, coat: 0x27716e, pack: true }
  )
}
