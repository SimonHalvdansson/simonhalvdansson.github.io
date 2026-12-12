// The LTH stop. Chassis follow the rails independently, allowing each
// articulated car to turn into the grass reservation along Sölvegatan.
import { T } from './kit.js'
import { both, HALF, GLASS, GLOW, GRASS, PAVE, WOOD } from './model.js'
import { moving } from './traffic.js'
import { visitor } from './crowd.js'
import { bench, path, parkLamp } from './gardens.js'

const green = 0x87cf38,
  black = 0x19313e,
  dark = 0x162234,
  metal = 0xaac1cb
function carriage(p, j, dir) {
  const head = Math.abs(j) === 2
  const v = j < 0 ? p.at(0, 0, 0, Math.PI) : p
  v.block(black, 0, 0.245, 0, 2.777, 0.334, 1.35)
  v.block(green, 0, 0.561, 0, 2.981, 0.577, 1.719)
  v.block(0x102132, 0, 1.43, 0, 2.994, 1.17, 1.744)
  v.block(green, 0, 2.08, 0, 2.99, 0.276, 1.718)
  v.block(0x3f4950, 0, 2.239, 0, 2.641, 0.117, 1.471)
  if (j !== 0) {
    v.block(0x525e62, -1.551, 1.21, 0, 0.375, 1.858, 1.432)
    for (const k of both) v.block(0x1c2c31, -1.551 + k * 0.089, 1.22, 0, 0.057, 1.864, 1.454)
  }
  if (head) {
    // Sloping cab glass, destination indicator and end lights.
    v.block(0x34535e, -0.36, 2.363, 0, 1.649, 0.233, 1.119)
    const face = v.at(1.483, 0, 0, HALF)
    face.block(green, 0, 0.588, 0.133, 1.637, 0.627, 0.335)
    face.block(black, 0, 0.361, 0.158, 1.602, 0.16, 0.381)
    face.quad(
      0x193850,
      [-0.824, 0.886, 0.331],
      [0.824, 0.886, 0.331],
      [0.794, 1.924, 0.085],
      [-0.794, 1.924, 0.085],
      GLASS
    )
    face.block(0x0a1922, 0, 1.891, 0.097, 1.67, 0.261, 0.122)
    face.sign(dir > 0 ? '1   ESS' : '1   Lund C', 0, 1.88, 0.173, 1.483, 0.223, '#ffd34b')
    for (const s of both) {
      face.block(j * dir > 0 ? 0xfff2b3 : 0xff4734, 0.59 * s, 0.717, 0.312, 0.348, 0.137, 0.045, GLOW)
      face.beam(dark, [s * 0.811, 0.865, 0.33], [s * 0.817, 1.955, 0.049], 0.086)
      face.tri(0x132c3f, [s * 0.816, 0.872, 0.33], [s * 0.813, 1.94, 0.009], [s * 0.814, 0.858, 0], GLASS)
    }
  }
  for (const s of both) {
    const t = v.at(0, 0, 0, s > 0 ? 0 : Math.PI)
    for (const k of both) {
      t.block(0x161d2d, k * 0.958, 0.208, 0.652, 0.454, 0.416, 0.152)
      t.block(0x62656a, k * 0.958, 0.189, 0.731, 0.263, 0.227, 0.031)
    }
    for (let i = -1; i <= 1; i++) {
      const x = i * 0.973
      t.pane(0x315064, x, 1.421, 0.879, 0.873, 0.821, GLASS)
      t.pane(0x486772, x, 1.685, 0.894, 0.87, 0.064)
      t.tri(0x5cb83e, [x - 0.452, 0.377, 0.868], [x + 0.451, 0.382, 0.868], [x + 0.316, 0.737, 0.868])
    }
    if (j % 2 === 0) {
      const d = t.at((head ? -0.758 : 0.092) * s, 0, 0.892)
      d.block(black, 0, 1.123, 0, 1.134, 1.666, 0.046)
      for (const k of both) {
        d.pane(0x355567, k * 0.249, 1.173, 0.029, 0.422, 1.36, GLASS)
        d.block(0xff8d26, k * 0.532, 1.147, 0.027, 0.048, 1.628, 0.047)
      }
    }
  }
  if (j === 0) {
    for (const i of both) {
      v.beam(dark, [-0.691, 2.265, 0.258 * i], [0.647, 2.961, 0.244 * i], 0.051)
      v.beam(dark, [0.647, 2.961, 0.244 * i], [-0.534, 3.642, 0.345 * i], 0.056)
      v.block(metal, -0.534, 3.647, 0.515 * i, 0.168, 0.067, 0.308)
    }
    v.block(black, -0.534, 3.685, 0, 0.171, 0.054, 1.433)
  }
}

export function tramDistance(t, sign, station, length) {
  // Constant deceleration, a six second dwell, then pull away from the
  // stop. Both wrap points lie beyond the visible district.
  const speed = 9.62,
    ramp = 2.11,
    stop = 6.2
  const period = length / speed + ramp + stop
  const origin = (sign > 0 ? station : length - station) / speed + ramp * 0.5
  const clock = ((t + origin + (sign > 0 ? 1.222 : period * 0.545)) % period) - origin
  const elapsed = Math.max(0, -clock, clock - stop)
  const d = speed * (elapsed < ramp ? elapsed ** 2 / (2 * ramp) : elapsed - ramp * 0.5)
  return station + sign * (clock < 0 ? -d : d)
}

function platform(p, s) {
  const walk = p.at(0, 0.084, s * 3.146, s === 1 ? Math.PI : 0)
  walk.block(0xb2b2af, 0, 0.13, 0, 18.983, 0.261, 2.011, PAVE)
  walk.plane(0xfff0c7, 0, 0.269, 0.756, 18.793, 0.114)
  const cover = walk.at(-3.239, 0, 0)
  for (const k of both) {
    cover.block(0x283645, k * 3.222, 1.47, -0.632, 0.109, 2.443, 0.116)
    cover.block(0x263945, k * 3.222, 2.641, 0.008, 0.109, 0.107, 1.704)
    cover.block(0x89afbd, k * 3.277, 1.391, -0.063, 0.047, 2.206, 1.113, GLASS)
    parkLamp(walk, k * 8.143, 0.231, -0.769, 0.87)
    bench(cover, k * 1.62, 0.264, -0.077, 0, 0.764)
  }
  for (let j = -2; j <= 2; j++) {
    cover.block(0x466879, j * 1.257, 1.468, -0.643, 1.208, 2.234, 0.034, GLASS)
    cover.block(black, j * 1.257 - 0.627, 1.438, -0.643, 0.041, 2.391, 0.1)
    cover.block(0xa7d9d7, j * 1.257, 1.593, -0.602, 1.213, 0.071, 0.052)
  }
  cover.block(0x142833, 0, 2.791, 0.017, 7.653, 0.149, 2.071)
  for (let i = -5; i <= 5; i++) cover.block(0xbc925d, i * 0.637, 2.69, 0.135, 0.375, 0.078, 1.67, WOOD)
  cover.block(0x2d5057, 0, 2.883, 0.017, 7.331, 0.065, 1.837)
  cover.block(0xe3f3ee, 0, 2.681, 0.95, 6.987, 0.064, 0.123, GLOW)
  walk.block(0x243549, -7.54, 1.766, 0.165, 0.123, 3.006, 0.124)
  const info = walk.at(-7.54, 2.618, 0.165)
  info.block(0x132b47, 0, 0, 0, 2.42, 1.04, 0.141)
  for (const d of both) {
    const side = info.at(0, 0, 0, d > 0 ? 0 : Math.PI)
    side.sign('LTH', -0.114, 0.173, 0.08, 1.817, 0.576, '#fffde8')
    side.sign(s < 0 ? '1    Lund C' : '1    ESS', 0.024, -0.247, 0.08, 1.931, 0.288, '#aaf088')
  }
  walk.block(0x2e444e, 5.427, 0.994, -0.437, 0.533, 1.452, 0.395)
  walk.pane(0xbce5db, 5.428, 1.288, -0.208, 0.379, 0.479, GLOW)
  visitor(walk, 4.329, 0.272, -0.07, 0.724, s > 0 ? 1 : 2, s > 0 ? 0xeb8227 : 0xf96061, 0.864, { pack: true })
  visitor(walk, -4.658, 0.267, 0.394, -0.462, 0, 0x147263, 0.891)
}

export function railway(b, root, animate) {
  const nodes = [
    [-133, -48.737],
    [-62, -48.737],
    [-41, -48.737],
    [-30, -48.737],
    [-22.3, -48.79],
    [-17.901, -49.832],
    [-14.985, -52.813],
    [-13.673, -57.502],
    [-12.94, -62.56],
    [-9.21, -68.727],
    [3.373, -72.335],
    [9.991, -79.36],
    [10.272, -104.25],
    [10.272, -136]
  ]
  const rail = new T.CatmullRomCurve3(nodes.map(([x, z]) => new T.Vector3(x, 0, z)))
  rail.arcLengthDivisions = 640
  const length = rail.getLength()
  const pts = rail.getSpacedPoints(162).map((v) => [v.x, v.z])
  const atStop = pts.reduce((a, q, i) => (Math.abs(q[0] + 30) < Math.abs(pts[a][0] + 30) ? i : a), 0)
  const station = (length * atStop) / 162
  b.path(0x647565, pts, 5.732, 0.131, PAVE)
  b.path(0x78a658, pts, 5.298, 0.144, GRASS)
  for (const s of both) {
    for (const i of both) b.path(0x484858, pts, 0.093, 0.155, 0, s * 1.187 + i * 0.536)
    b.path(0x484548, pts, 0.039, 3.869, 0, s * 1.187)
    platform(b.at(-30, 0, -48.737), s)
  }
  for (let i = 3; i < pts.length - 1; i += 8) {
    const [x, z] = pts[i],
      [u, v] = pts[i + 1]
    const p = b.at(x, 0.113, z, Math.atan2(z - v, u - x))
    p.tower(black, 0, 2.135, 0, 0.047, 0.091, 4.369, 7)
    p.block(black, 0, 3.968, 0, 0.096, 0.078, 3.762)
    for (const s of both) p.beam(black, [0, 4.272, 0], [0, 3.986, s * 1.796], 0.041)
  }
  const road = b.at(-50, 0, -48.737)
  road.plane(0x646668, 0, 0.147, 0, 5.441, 5.786)
  for (const s of both) {
    const light = road.at(3.33 * s, 0, 3.267 * s, s > 0 ? 0 : Math.PI)
    light.tower(black, 0, 1.547, 0, 0.058, 0.074, 3.061, 7)
    light.block(0x17282f, 0, 2.775, 0, 0.39, 0.823, 0.277)
    light.block(0xff4426, 0, 3.007, 0.137, 0.208, 0.176, 0.043, GLOW)
  }
  path(
    b,
    [
      [-42.151, -41.207],
      [-42.151, -54.866],
      [-25.048, -54.866]
    ],
    1.8,
    0.151
  )
  path(
    b,
    [
      [-39.139, -45.446],
      [-41.948, -45.499]
    ],
    2.135,
    0.181
  )
  path(
    b,
    [
      [-20.808, -45.758],
      [-18.209, -45.634],
      [-11.178, -42.123],
      [1.433, -42.127]
    ],
    1.592,
    0.147
  )
  for (const dir of both)
    for (let j = -2; j <= 2; j++) {
      const center = new T.Vector3(),
        axis = new T.Vector3()
      moving(
        b,
        root,
        animate,
        (p) => carriage(p, j, dir),
        (g, t) => {
          const d = tramDistance(t, dir, station, length) + j * 3.184
          const u = Math.max(0, Math.min(1, d / length))
          rail.getPointAt(u, center)
          rail.getTangentAt(u, axis)
          g.position.set(center.x - axis.z * 1.187 * dir, 0.18, center.z + axis.x * 1.187 * dir)
          g.rotation.y = Math.atan2(-axis.z, axis.x)
        }
      )
    }
}
