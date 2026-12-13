import { T, TAU } from './kit.js'
import { GLOW, GRASS, PAVE, WOOD, LEAF, SNOW, both, tint } from './model.js'

// The banks share vertices with openings in the terrain so the court sits in
// an actual body of water. The same edge can carry a footpath or a quay.
export function outline(points, steps = 3) {
  const line = new T.CatmullRomCurve3(
    points.map(([x, z]) => new T.Vector3(x, 0, z)),
    true,
    'centripetal'
  )
  return line
    .getPoints(points.length * steps)
    .slice(0, -1)
    .map((v) => [v.x, v.z])
}
export function lawn(b, c, y, edges, open = [], f = GRASS) {
  const convert = (path) => path.map(([x, z]) => new T.Vector2(x, z))
  const data = [edges, ...open].flat().map(([x, z]) => [x, y, z])
  const list = T.ShapeUtils.triangulateShape(convert(edges), open.map(convert))
  for (const [i, j, k] of list) b.tri(c, data[k], data[j], data[i], f)
}
export function bank(b, edge, h = 0.16, stone = 0x776554, grass = 0xa7c54a, deck = false) {
  for (let i = 0; i < edge.length; i++) {
    const [x, z] = edge[i],
      [u, v] = edge[(i + 1) % edge.length]
    b.quad(
      tint(stone, 0.89 + b.r() * 0.21),
      [x, -1.28, z],
      [u, -1.28, v],
      [u, h - 0.18, v],
      [x, h - 0.18, z],
      PAVE
    )
    b.quad(grass, [x, h - 0.18, z], [u, h - 0.18, v], [u, h, v], [x, h, z], deck ? PAVE : GRASS)
    if (!deck)
      for (let j = 0; j < 3; j++) {
        const k = b.r(),
          r = 0.22 + 0.36 * b.r()
        b.stone(
          b.pick([stone, 0x9b8874, 0x696653, 0x727a5e]),
          x + (u - x) * k,
          -0.49,
          z + (v - z) * k,
          r,
          r * (0.4 + b.r()),
          r * 1.1,
          5
        )
      }
  }
}
export const bounds = [
  [-154, -154],
  [154, -154],
  [154, 154],
  [-154, 154]
]
export function path(b, pts, w, y = 0.029, col = 0xc4b394, edge = 0x918676) {
  b.path(edge, pts, w + 0.28, y - 0.014)
  b.path(col, pts, w, y, PAVE)
}
export function street(b, pts, w, y = 0.02, night = false, snow = false) {
  b.path(snow ? 0x8a92ab : night ? 0x655066 : 0xa5988e, pts, w + 2.6, y, PAVE)
  b.path(snow ? 0xc3cfe4 : night ? 0x363142 : 0x656477, pts, w, y + 0.021)
  for (const s of both) b.path(snow ? 0xffffff : 0xe9dcca, pts, 0.067, y + 0.031, 0, s * (w * 0.5 - 0.119))
  for (let i = 0; i < pts.length - 1; i++) {
    const [x, z] = pts[i],
      [a, c] = pts[i + 1],
      length = Math.hypot(a - x, c - z)
    const g = b.at(x, y + 0.04, z, Math.atan2(z - c, a - x))
    for (let j = 1.5; j < length - 1; j += 3.6) g.plane(0xffe8bc, j, 0, 0, 1.52, 0.076, night ? GLOW : 0)
  }
}
const palettes = {
  lime: [0x3d812d, 0x70a92e, 0xa2ce38, 0xc7dc42],
  birch: [0x337636, 0x65ab31, 0xa2cf39, 0xdade4f],
  maple: [0x8a192a, 0xc82f15, 0xf35b17, 0xff8d17],
  amber: [0xbf3921, 0xe96110, 0xff9917, 0xffce23],
  park: [0x236636, 0x428b31, 0x72ae39, 0x9bc534],
  pink: [0xb64b71, 0xe86a97, 0xffa2bf, 0xffd1da],
  willow: [0x516b12, 0x839c28, 0xa5b238, 0xb1c639],
  royal: [0x155952, 0x1f7358, 0x479763, 0x7cba66],
  violet: [0x501774, 0x9930b7, 0xe141dc, 0xfa7dff]
}
export function broadleaf(b, x, y, z, s, kind = 'park', detail = 1) {
  const tree = b.at(x, y, z, b.r() * TAU, s)
  const bark = kind === 'birch' ? 0xfff0dd : kind === 'pink' ? 0x62363b : 0x654030
  const crown = palettes[kind],
    willow = kind === 'willow',
    height = kind === 'birch' ? 1.31 : 1,
    spread = kind === 'birch' ? 0.72 : willow ? 1 : 0.9
  tree.tower(bark, 0, 1.14, 0, 0.112, 0.222, 2.62, detail ? 10 : 6, WOOD)
  if (kind === 'birch' && detail) {
    // Stagger the dark marks around the tapered white trunk.
    for (let i = 0; i < 16; i++) {
      const h = 0.16 + 0.116 * i
      tree.at(0, h, 0, i * 2.4).pane(0x554142, 0, 0, 0.22 - h * 0.042, 0.066 + 0.038 * (i % 3), 0.047)
    }
  }
  if (!detail) {
    tree.turn(
      crown[2],
      0,
      1,
      0,
      [
        [0, 0],
        [0.68 * height, 1.45 * spread, 1.52 * spread, crown[0]],
        [1.94 * height, 1.84 * spread, 1.79 * spread, crown[1]],
        [3.19 * height, 1.17 * spread, 1.1 * spread, crown[2]],
        [3.65 * height, 0, 0, crown[3]]
      ],
      10,
      LEAF,
      0,
      true
    )
    return
  }
  const count = detail === 2 ? 11 : 7
  for (let j = 0; j < count; j++) {
    const a = j * 2.39996,
      f = j / (count - 1),
      r = spread * (1 - f ** 1.94) * (1.47 + b.r() * 0.42)
    const ax = r * Math.cos(a),
      az = r * Math.sin(a),
      h = height * (2.4 + f * 1.57 + b.r() * 0.4)
    if (j < 6) {
      const fork = [ax * 0.45, h * 0.68, az * 0.45]
      tree.beam(bark, [0, 0.91 + j * 0.116, 0], fork, 0.134, 0.134, WOOD)
      tree.beam(bark, fork, [ax, h, az], 0.09, 0.09, WOOD)
      if (detail === 2) tree.beam(bark, fork, [ax - az * 0.38, h - 0.16, az + ax * 0.38], 0.065, 0.065, WOOD)
    }
    const wide = spread * (1.14 + b.r() * 0.44),
      colour = tint(crown[1 + (f > 0.37) + (f > 0.77)], 0.91 + b.r() * 0.117)
    tree.stone(
      colour,
      ax,
      h,
      az,
      wide,
      (0.85 + 0.28 * b.r()) * height,
      wide * 0.94,
      detail === 2 ? 10 : 7,
      LEAF
    )
    if (detail === 2) {
      tree.stone(
        tint(colour, 1.105),
        ax + 0.32,
        h + 0.43,
        az + 0.32,
        wide * 0.69,
        0.836,
        wide * 0.69,
        6,
        LEAF
      )
      for (let k = 0; k < 4; k++) {
        const angle = b.r() * TAU
        const q = wide * 0.87
        const p = tree.at(ax + Math.cos(angle) * q, h + 0.12 + b.r() * 0.56, az + Math.sin(angle) * q)
        p.stone(tint(colour, 0.98 + b.r() * 0.135), 0, 0, 0, 0.47, 0.416, 0.452, 5, LEAF)
      }
    }
    if (willow) {
      for (let k = 0; k < 8; k++) {
        const a = k * 0.785
        tree.stone(
          tint(colour, 0.89 + b.r() * 0.215),
          ax + Math.sin(a) * wide * 0.82,
          h - 1.21,
          az + Math.cos(a) * wide * 0.82,
          0.244,
          1.32 + b.r() * 0.6,
          0.268,
          5,
          LEAF
        )
      }
    }
  }
}
export function fir(b, x, y, z, s, snow = false, lod = 1) {
  const g = b.at(x, y, z, b.r() * TAU, s)
  g.tower(0x4b3839, 0, 1.27, 0, 0.105, 0.187, 2.76, lod ? 10 : 6, WOOD)
  // Each tier has a dark underside, drooping branch tips and a lighter
  // shoulder. Snow follows the same boughs so it never floats above them.
  const n = [12, 24, 36][lod],
    tiers = 3 + lod
  const width = 1.39 + 0.11 * Math.sin(g.yaw * 3)
  for (let i = 0; i < tiers; i++) {
    const f = i / (tiers - 1)
    const w = width * (1 - 0.56 * f)
    const h = 1.16 + f * (lod ? 2.92 : 2.54)
    const top = (lod ? 2.1 : 2.46) - 0.68 * f
    const col = tint(0x22785b, 0.65 + f * 0.47)
    const coat = snow ? tint(0xecf7ff, 0.88 + f * 0.12) : col
    const apex = g.curved(0, h + top, 0, 0, 1, 0)
    const base = g.pt(0, h + 0.17, 0)
    const tips = [],
      lip = [],
      crown = []
    for (let j = 0; j < n; j++) {
      const a = (j * TAU) / n + i * 0.73
      const sx = Math.sin(a),
        sz = Math.cos(a)
      const wave = Math.sin(3 * a + i + g.yaw) + 0.42 * Math.sin(5 * a - i)
      const lobe = Math.cos((j * Math.PI) / (lod ? 2 : 1))
      const r = w * (0.953 + 0.093 * lobe + 0.082 * wave)
      const y = h - 0.103 * lobe + wave * 0.123
      tips.push(g.curved(r * sx, y, r * sz, sx, -0.3, sz))
      if (snow) lip.push(g.curved(r * sx * 0.92, y + 0.245, r * sz * 0.92, sx, 0.23, sz))
      if (lod || snow) {
        const radius = r * 0.49 + w * 0.27
        crown.push(g.curved(radius * sx, (h + y) / 2 + top * 0.34, radius * sz, sx, 0.86, sz))
      }
    }
    const rim = snow ? lip : tips
    const ring = crown.length ? crown : rim
    for (let j = 0; j < n; j++) {
      const k = (j + 1) % n
      g.buf.emit(tint(col, 0.68), LEAF, base, tips[k], tips[j])
      if (snow) g.buf.emit(col, LEAF, tips[j], tips[k], lip[k], lip[j])
      if (crown.length) g.buf.emit(coat, snow ? SNOW : LEAF, rim[j], rim[k], crown[k], crown[j])
      g.buf.emit(coat, snow ? SNOW : LEAF, ring[j], ring[k], apex)
    }
  }
}
export function bushes(b, x, y, z, s, kind = 'park', count = 7) {
  const c = palettes[kind]
  for (let i = 0; i < count; i++) {
    const w = s * (0.54 + b.r() * 0.42),
      dx = (b.r() - 0.5) * s * 2.3,
      dz = (b.r() - 0.5) * s * 1.32
    b.stone(c[(b.r() * 3.3) | 0], x + dx, y + w * 0.51, z + dz, w, w * 0.91, w * 0.85, 6, LEAF)
  }
}
export function reeds(b, x, z) {
  for (let i = 0; i < 22; i++) {
    const p = b.at(x + (b.r() - 0.5) * 1.44, -0.59, z + b.r() * 0.82, b.r() * TAU)
    const h = 0.24 + b.r() * 0.99
    const c = b.pick([0x919c22, 0x79a739, 0x95b54e, 0x366f32])
    p.tri(c, [-0.058, 0, 0], [0.058, 0, 0], [0.157, h, 0], LEAF)
    if (i % 4 === 1) {
      p.tower(0x9d9d31, 0, 0.52, 0, 0.013, 0.018, 1.12, 4)
      p.tower(0x743c26, 0, 1.12, 0, 0.043, 0.053, 0.34, 5)
    }
  }
}
export function parkLamp(b, x, y, z, s = 1, tint = 0xfff2bf) {
  const p = b.at(x, y, z, 0, s),
    post = 0x264451
  p.turn(
    post,
    0,
    0,
    0,
    [
      [0, 0.194],
      [0.23, 0.166],
      [0.61, 0.121],
      [0.69, 0.081],
      [3.21, 0.049],
      [3.4, 0.222]
    ],
    9
  )
  p.turn(
    tint,
    0,
    3.4,
    0,
    [
      [0, 0.21],
      [0.423, 0.288],
      [0.52, 0.23]
    ],
    9,
    GLOW
  )
  p.turn(
    post,
    0,
    3.866,
    0,
    [
      [0, 0.331],
      [0.13, 0.205],
      [0.23, 0.058],
      [0.33, 0]
    ],
    9
  )
  for (const i of both) p.beam(post, [i * 0.138, 3.404, 0.126], [i * 0.181, 3.866, 0.183], 0.024)
}
export function bench(b, x, y, z, ang = 0, s = 1, col = 0xc87e46) {
  const g = b.at(x, y, z, ang, s)
  for (const i of both) {
    g.block(0x1d4149, i * 0.98, 0.234, 0, 0.11, 0.46, 0.67)
    g.beam(0x1d4149, [i * 0.98, 0.33, -0.25], [i * 0.98, 1.14, -0.414], 0.076)
  }
  for (let j = 0; j < 4; j++) {
    g.block(col, 0, 0.53, -0.249 + j * 0.179, 2.51, 0.068, 0.156, WOOD)
    if (j < 3) g.block(col, 0, 0.71 + j * 0.18, -0.287 - j * 0.051, 2.47, 0.143, 0.094, WOOD)
  }
}
export function fence(b, p, q, h = 1, col = 0x30444d, thick = 0.064, spacing = 1.77) {
  const length = Math.hypot(p[0] - q[0], p[2] - q[2]),
    n = Math.ceil(length / spacing)
  const g = b.at(...p, Math.atan2(p[2] - q[2], q[0] - p[0]))
  for (let j = 0; j <= n; j++) g.block(col, (j * length) / n, h * 0.5, 0, thick, h, thick)
  for (const k of [0.44, 1]) g.block(col, length * 0.5, h * k, 0, length + 0.033, thick * 0.81, thick)
}
// Continuous ridgeline, with the snow line meeting each face at a different
// height. Multiple strips hide the silhouette changes when orbiting the park.
export function mountains(b, snowy = false) {
  const n = 199
  for (let row = 0; row < 2; row++) {
    const wave = (t) =>
      Math.cos(t * 7.93 + 1.6 * row) * 0.193 +
      Math.sin(t * 3.1 + row) * 0.24 +
      Math.cos(t * 13.6 + row * 3) * 0.14
    let previous, first
    for (let i = 0; i <= n; i++) {
      const angle = (i * TAU) / n
      const radius = 85 + row * 24 + Math.cos(angle * 6.43) * 5.14
      const high = (snowy ? 12.71 : 8.31) * (1.11 + row * 0.27 + wave(angle) + b.r() * 0.196)
      const line = []
      for (let j = 0; j <= 5; j++) {
        const t = angle + Math.sin(i * 0.097 + j * 0.63) * 0.036,
          rad = radius + j * 6.628 + b.r() * 3.4
        const y = j === 0 ? -1.54 : high * [0, 0.29, 0.528, 0.64 + 0.143 * b.r(), 0.891, 1][j]
        line.push([rad * Math.sin(t), y, rad * Math.cos(t)])
      }
      if (!i) first = line
      if (i === n) line.splice(0, line.length, ...first)
      const cols = snowy
        ? [0x1a3153, 0x253560, 0x314e75, 0x6179a8, 0x92aacd]
        : [0x26304a, 0x333043, 0x58304a, 0x75455a, 0x905455]
      if (previous)
        for (let j = 0; j < 5; j++) {
          const color = tint(cols[j], 0.81 + b.r() * 0.31)
          b.tri(color, previous[j], previous[j + 1], line[j + 1])
          b.tri(tint(color, 0.96), previous[j], line[j + 1], line[j])
        }
      previous = line
    }
  }
}
