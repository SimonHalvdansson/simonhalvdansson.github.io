import { group } from './kit.js'
import { both, HALF, start, GLOW } from './model.js'
import { moving } from './traffic.js'

// Tiny spectators for the quays, campus and hills. The bodies share a local
// skeleton, so a figure can sit in a dinghy or swing its feet on a walk.
const white = 0xfff3dd,
  ink = 0x1b2031,
  navy = 0x203554
const coats = [0x178d91, 0x386ab6, 0xe25835, 0xf5a733, 0x772641, 0x3c8567]
const fur = [0xee7a27, 0xfff0d4, 0xb36d48, 0x87889e, 0xda8d44, 0xdfc9a4]
export function friend(p, opts = {}) {
  const i = opts.kind ?? 0,
    fox = i % 4 === 0,
    rabbit = i % 4 === 1,
    bear = i % 4 === 2
  const hair = fur[i % fur.length],
    dress = opts.coat ?? coats[i % coats.length],
    head = p.at(0, 0.87, 0, opts.turn || 0)
  p.turn(
    dress,
    0,
    0,
    0,
    [
      [0.21, 0.206, 0.174],
      [0.253, 0.224, 0.178],
      [0.522, 0.189, 0.147],
      [0.587, 0.116, 0.112]
    ],
    9
  )
  p.tower(opts.suit ? ink : 0xffd645, 0, 0.536, 0, 0.174, 0.188, 0.07, 10)
  if (opts.suit) {
    p.tri(white, [-0.118, 0.534, 0.136], [0, 0.342, 0.171], [0.115, 0.534, 0.136])
    p.beam(0x199569, [0, 0.53, 0.16], [0, 0.291, 0.197], 0.049)
  } else if (!opts.noBadge) {
    p.pane(white, 0, 0.376, 0.18, 0.092, 0.102)
    p.pane(dress, 0.009, 0.374, 0.186, 0.028, 0.073)
  }
  for (const s of both) {
    const y = s > 0 && opts.wave ? 0.739 : opts.sit ? 0.423 : 0.299
    const z = opts.sit ? 0.289 : 0.081
    p.beam(dress, [s * 0.157, 0.475, 0], [s * 0.32, y, z], 0.12, 0.125)
    p.round(hair, s * 0.325, y, z, 0.073, 0.089, 0.08, 6, 3)
    if (opts.legs !== false) foot(p, s, opts.sit)
  }
  head.round(hair, 0, -0.026, 0, 0.364, 0.314, 0.316, 10, 5)
  for (const s of both) {
    const ear = head.at(s * 0.214, 0.151, 0.027)
    if (bear) {
      ear.round(hair, 0, 0.084, 0, 0.126, 0.139, 0.118, 7, 4)
      ear.round(0x975130, 0, 0.079, 0.067, 0.081, 0.08, 0.086, 6, 3)
    } else if (rabbit) {
      ear.round(hair, -s * 0.07, 0.232, 0, 0.096, 0.293, 0.098, 7, 5)
      ear.round(0xf6a895, -s * 0.07, 0.234, 0.055, 0.054, 0.228, 0.066, 6, 4)
    } else {
      ear.tower(ink, 0, 0.122, 0, 0.021, 0.142, 0.315, 5)
      ear.tri(0xffc7a3, [-0.088, 0.006, 0.137], [0.086, 0.006, 0.137], [0.006, 0.222, 0.05])
    }
    if (fox) head.round(white, s * 0.123, -0.134, 0.19, 0.202, 0.13, 0.113, 7, 4)
    head.round(ink, s * 0.122, -0.003, 0.284, 0.044, 0.061, 0.042, 6, 4)
    head.stone(white, s * 0.119 - 0.013, 0.022, 0.319, 0.013)
  }
  head.round(white, 0, -0.118, 0.282, 0.15, 0.1, 0.098, 7, 4)
  head.round(ink, 0, -0.067, 0.368, 0.061, 0.041, 0.042, 7, 3)
  if (opts.cap) {
    const c = opts.cap
    head.turn(
      c,
      0,
      0,
      0,
      [
        [0.14, 0.309, 0.253],
        [0.217, 0.281, 0.249],
        [0.312, 0.219, 0.223],
        [0.352, 0]
      ],
      9
    )
    if (opts.winter) {
      head.tower(white, 0, 0.169, 0, 0.322, 0.328, 0.079, 10)
      head.round(white, 0, 0.357, 0, 0.093, 0.093, 0.093, 7, 4)
    } else head.tower(c, 0, 0.144, 0.201, 0.207, 0.211, 0.041, 10)
  }
  if (fox && !opts.sit && !opts.pack) {
    p.beam(hair, [-0.131, 0.27, -0.096], [-0.354, 0.452, -0.345], 0.181)
    p.beam(white, [-0.354, 0.452, -0.345], [-0.409, 0.56, -0.357], 0.128)
  }
  if (opts.pack) {
    p.block(0x364861, 0, 0.384, -0.189, 0.344, 0.333, 0.199)
    p.block(0xcc7b31, 0, 0.349, -0.296, 0.259, 0.209, 0.042)
    p.block(0xf2aa4d, 0, 0.411, -0.319, 0.238, 0.061, 0.022)
  }
}
function foot(p, s, sit = false) {
  p.beam(navy, [s * 0.112, 0.247, 0], [s * 0.134, sit ? 0.13 : 0.065, sit ? 0.306 : 0], 0.123)
  p.block(white, s * 0.134, sit ? 0.111 : 0.061, sit ? 0.339 : 0.032, 0.146, 0.112, 0.217)
}

export function visitor(b, x, y, z, a, kind = 0, coat, s = 0.84, opts = {}) {
  friend(b.at(x, y, z, a, s), { kind, coat, ...opts })
  b.oval(0x675a56, x, y + 0.018, z, 0.24 * s, 0.2 * s, 7)
}

// Smoothed waypoint paths. The return journey turns at each end without
// teleporting anyone across the scene. Paths carry [x, z] in world space.
export function pedestrian(b, root, animate, points, y, opts = {}) {
  const lengths = [0]
  for (let i = 1; i < points.length; i++) {
    const [x, z] = points[i - 1],
      q = points[i]
    lengths.push(lengths[i - 1] + Math.hypot(x - q[0], z - q[1]))
  }
  const span = lengths.at(-1)
  const pt = (d) => {
    let j = 1
    while (j < points.length - 1 && lengths[j] < d) j++
    const a = points[j - 1],
      q = points[j],
      f = (d - lengths[j - 1]) / (lengths[j] - lengths[j - 1])
    return [a[0] + f * (q[0] - a[0]), a[1] + f * (q[1] - a[1])]
  }
  const period = span / (opts.speed ?? 1.132)
  const step = (t) => 0.5 - 0.5 * Math.cos((t / period + (opts.phase ?? 0.22)) * Math.PI)
  const scale = opts.scale ?? 0.869,
    legs = []
  const g = moving(
    b,
    root,
    animate,
    (p) => {
      friend(p, { ...opts, legs: false })
      for (const s of both) {
        const joint = group(p.buf.parent, 0, 0.204, 0)
        const q = start(joint, b.buf.material)
        foot(q.at(0, -0.204, 0), s)
        q.end()
        legs.push(joint)
      }
    },
    (o, t) => {
      const d = step(t) * span
      const [x, z] = pt(d),
        [px, pz] = pt(d - 0.372),
        [nx, nz] = pt(d + 0.372)
      const stride = 11.734 * d
      const lean = Math.sin(stride) * 0.641
      legs[0].rotation.x = lean
      legs[1].rotation.x = -lean
      o.position.set(x, y + 0.024 * Math.abs(Math.cos(stride)), z)
      const turn = Math.tanh(Math.sin((t / period + (opts.phase ?? 0.22)) * Math.PI) * 15)
      o.rotation.y = Math.atan2(nx - px, nz - pz) + HALF * (1 - turn)
      o.rotation.z = 0.047 * Math.sin(stride + 0.347)
    }
  )
  g.scale.setScalar(scale)
  return g
}

// A rider on a closed circuit. The curve is supplied by the district so
// all four wheels in a passing pair stay on the cycle paths.
export function cyclist(b, root, animate, route, speed, phase, coat, kind, scale = 0.838) {
  const rider = moving(
    b,
    root,
    animate,
    (g) => {
      for (const s of both) {
        const x = s * 0.56
        g.arch(ink, x, 0.316, 0, 0.298, 0.05, 0.066, 12)
        for (let j = 0; j < 4; j++) {
          const a = (Math.PI * j) / 4
          const r = 0.284 * Math.cos(a),
            h = 0.284 * Math.sin(a)
          g.beam(0xbfd4d6, [x - r, 0.316 - h, 0], [x + r, 0.316 + h, 0], 0.013)
        }
        g.beam(coat, [x, 0.316, 0], [s * 0.214, 0.788, 0], 0.043)
        g.beam(coat, [x, 0.316, 0], [0.018, 0.34, 0], 0.04)
      }
      g.beam(coat, [-0.218, 0.802, 0], [0.196, 0.794, 0], 0.041)
      g.beam(coat, [-0.218, 0.802, 0], [0.018, 0.34, 0], 0.049)
      g.beam(white, [0.562, 0.311, 0], [0.185, 1.042, 0], 0.042)
      g.block(0x2c3e4a, 0.199, 1.031, 0, 0.066, 0.071, 0.49)
      g.block(ink, -0.216, 0.826, 0, 0.279, 0.048, 0.135)
      g.block(teak, 0.49, 1.09, 0.002, 0.272, 0.223, 0.308)
      g.block(ink, 0.49, 1.203, 0.002, 0.215, 0.02, 0.244)
      g.block(white, 0.636, 1.074, 0, 0.059, 0.097, 0.175, GLOW)
      friend(g.at(-0.129, 0.654, 0, HALF, 0.823), { kind, coat, sit: true, cap: 0xffb026, pack: true })
    },
    (o, t) => {
      const u = (t * speed + phase) % 1
      const v = route.getPointAt(u),
        n = route.getTangentAt(u)
      const a = route.getTangentAt((u + 0.006) % 1)
      o.rotation.set(0, Math.atan2(-n.z, n.x), 0, 'YXZ')
      o.rotateX(
        Math.max(-0.317, Math.min(0.317, (a.z * n.x - n.z * a.x) * 0.667)) + 0.042 * Math.sin(t * 5.63)
      )
      o.position.copy(v)
    }
  )
  rider.scale.setScalar(scale)
  return rider
}
const teak = 0xa56a31
