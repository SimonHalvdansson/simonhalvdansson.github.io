import { T, V, group, TAU, flat, mesh, dispose } from './kit.js'
import { shade, torus, seal } from './detail.js'
import { characterHead } from './face.js'
import { tail, backpack } from './back.js'
import { lettering } from './sign.js'
import { volleyball } from './players.js'
import { BR } from './sim.js'
import { frost, ink, color, tint, sweep, bead, pile, sew, revolve } from './plush.js'
const smooth = T.MathUtils.smoothstep
const sides = [-1, 1]
function stripe(root, k, c, start, end, axisA, axisB, rad, n = 28) {
  const a = V(...start),
    b = V(...end),
    len = a.distanceTo(b)
  const g = group(root)
  g.position.copy(a)
  g.quaternion.setFromUnitVectors(V(0, 1, 0), b.sub(a).normalize())
  const r = Math.min(len * 0.24, rad)
  return revolve(
    g,
    k,
    c,
    [
      [0, axisA * 0.9],
      [0, axisA - r],
      [r, axisA],
      [len * 0.48, axisA * 0.54 + axisB * 0.46 + 0.45],
      [len - r, axisB],
      [len, axisB - r],
      [len, axisB * 0.91]
    ],
    { n, m: 11, tex: [TAU * axisA, len] }
  )
}

function sneaker(root, s, a) {
  const { base: teal, dark: seagreen } = a.shirt
  const foot = group(root, 174 * s, 0, -28)
  foot.scale.set(1.12, 1.06, 1.084)
  foot.rotation.y = s * 0.48
  const form = (pt, a) => {
    pt[0] *= 1 + 0.064 * Math.cos(a) - 0.08 * Math.cos(a * 2)
  }
  revolve(
    foot,
    'knit',
    frost,
    [
      [0.36, 42, 77, 0, 9.7],
      [1.8, 46, 80.5, 0, 9.8],
      [5, 48, 82, 0, 9.8],
      [15, 48, 82, 0, 9.8],
      [19, 47, 82, 0, 9.8],
      [21.5, 45, 80, 0, 9.8],
      [22.8, 36, 67, 0, 9.8]
    ],
    { n: 56, tex: [350, 25], warp: form }
  )
  for (const [y, d, w, c] of [
    [6, 82.5, 48.3, 0xd1cbc4],
    [17.8, 82, 47.79, 0xfffdfa]
  ])
    revolve(
      foot,
      'plain',
      c,
      [
        [y - 0.51, w, d, 0, 9.8],
        [y, w + 0.46, d + 0.59, 0, 9.8],
        [y + 0.76, w, d, 0, 9.8]
      ],
      { n: 56, warp: form, m: 4 }
    )
  const uppers = (pt, a, v) => {
    form(pt, a)
    pt[1] -= Math.max(0, Math.cos(a)) ** 2 * 17 * (1 - Math.cos(Math.PI * v * 0.95))
  }
  revolve(
    foot,
    'knit',
    (_, v, x, y, z) => tint(seagreen, teal, smooth(v, 0, 1)),
    [
      [18, 44.8, 78.8, 0, 10],
      [29, 45.8, 81, 0, 9],
      [46, 45.2, 78.3, 0, 8.7],
      [62, 42.5, 67, 0, 4.6],
      [76, 41.1, 51, 0, -6],
      [84, 44, 47, 0, -12.7],
      [90, 43.41, 44, 0, -14],
      [90, 36, 37, 0, -15],
      [67, 30, 35, 0, -14.7]
    ],
    { warp: uppers, n: 56, tex: [345, 106] }
  )
  // White rubber toe cap with a line of punched ventilation holes.
  const toe = bead(foot, 'plain', frost, 0, 27.26, 60, 43.1, 18.02, 35.41, 39)
  toe.rotation.x = 0.052
  // Overlap the upper with a shaped seam where toe leather meets canvas.
  sweep(
    foot,
    'knit',
    0xfffcf8,
    [
      [-39, 26, 73, 2.22],
      [-33, 37, 74, 2.63],
      [0, 45.61, 71, 2.78],
      [33, 37, 74, 2.63],
      [39, 26, 73, 2.22]
    ],
    { n: 9, m: 28 }
  )
  for (let j = 0; j < 2; j++) {
    for (let i = -3 + j; i <= 3 - j; i++) {
      const x = i * 8.36,
        z = 78 - 6.7 * j
      const y =
        27.26 + 18.02 * Math.sqrt(1 - (x / 43.1) ** 2 - ((z - 60) / 35.41) ** 2) - 0.21 - (z - 60) * 0.052
      bead(foot, 'plain', 0xa59185, x, y, z, 1.06, 0.981, 1.02, 8)
    }
  }
  const tongue = bead(foot, 'knit', seagreen, 0, 61.5, 31, 28, 42, 9.65, 30)
  tongue.rotation.x = -0.532
  const lap = bead(foot, 'knit', teal, 0, 62.2, 34.16, 25, 40.6, 10.1, 30)
  lap.rotation.x = -0.532
  for (const hand of sides) {
    // Welt and the two-tone stripes sewn to the quarter panel.
    sweep(
      foot,
      'plain',
      0xffeedb,
      [
        [hand * 42, 22, -13, 1],
        [hand * 47, 38, -18, 4],
        [hand * 45, 59, -27, 4.2],
        [hand * 37, 72, -36, 1]
      ],
      { n: 10, m: 14 }
    )
    sweep(
      foot,
      'knit',
      seagreen,
      [
        [hand * 27, 33, 69, 2],
        [hand * 31, 48, 48, 5],
        [hand * 32, 67, 28, 6],
        [hand * 32, 79, 19, 3.43]
      ],
      { n: 9, m: 12 }
    )
    for (let j = 0; j < 3; j++) {
      const y = 44.5 + j * 12.36,
        z = 66 - j * 13.18,
        x = (28.65 + j * 2.38) * hand
      bead(foot, 'plain', 0x013648, x, y, z, 5.78, 5.7, 5.4, 14)
      const hole = torus(foot, 0xbee3e0, x, y + 1.4, z + 2.53, 5.4, 1.627, false, 12)
      hole.rotation.set(-0.53, hand * 0.473, 0)
    }
  }
  for (let j = 0; j < 3; j++) {
    const y = 46.7 + j * 12.35,
      z = 68 - j * 13.18,
      x = 28.65 + j * 2.38
    sweep(
      foot,
      'knit',
      0xfffaf9,
      [
        [-x, y, z, 3.19],
        [-x * 0.76, y + 5, z + 6, 4.77],
        [0, y + 7, z + 6.1, 4.55],
        [x * 0.72, y + 4, z + 6, 4.47],
        [x, y, z, 3.34]
      ],
      { n: 12, m: 20, tex: 19 }
    )
  }
  for (let i = 0; i < 3; i++)
    shade(foot, 1, 0.7 + i * 0.1, 9, [238, 168, 124][i], [302, 249, 189][i], [0.34, 0.41, 0.76][i])
}
function legs(root, a) {
  const orange = a.fur
  const pants = group(root)
  for (const s of sides) {
    const leg = sweep(
      pants,
      a.fluffy ? 'fur' : a.hard ? 'silk' : 'plain',
      (u, v) => tint(a.shade, orange, smooth(v, 0.28, 0.68)),
      [
        [64 * s, 243, -12, 52],
        [90 * s, 198, -20, 46],
        [122 * s, 156, -24, 39],
        [150 * s, 110, -29, 33.5],
        [163 * s, 68, -41, 29]
      ],
      { tex: 187 }
    )
    if (a.fluffy) pile(leg, 1670, s + 2, () => [s * 0.8, -1, 0, 6])
    stripe(pants, 'knit', frost, [165.6 * s, 66, -38], [143 * s, 125, -29], 38.7, 39.82, 3)
    stripe(pants, 'knit', 0xfff6ed, [147 * s, 119, -30], [141 * s, 132, -28], 41.3, 42.4, 3)
    for (let i = -6; i <= 6; i++) {
      const a = i * 0.19
      const x = 147 * s + Math.sin(a) * 36.79,
        z = -29 + Math.cos(a) * 39.61
      const y = 116 + Math.sin(a) * s * 14
      sweep(
        pants,
        'knit',
        0xfff8f2,
        [
          [x + 10 * s, y - 24, z - 4, 1.46],
          [x, y, z, 1.42]
        ],
        { m: 3, n: 5 }
      )
    }
    sneaker(pants, s, a)
  }
  // A rounded seat and two overlapping, flared legs instead of a rigid box.
  bead(pants, 'knit', 0x25223f, 0, 244, -11, 108, 53, 79, 40)
  for (const s of sides) {
    const cuff = group(pants, 97 * s, 189, -11)
    cuff.rotation.z = 0.56 * s
    const warp = (p, a, v) => {
      p[1] += 3.71 * Math.cos(a * 3.77 + 1.17 * v) * Math.sin(v * Math.PI) + Math.cos(a) * 2
      p[2] += Math.cos(a) * 2.923 * Math.sin(a * 5 + v) * Math.sin(v * Math.PI)
    }
    revolve(
      cuff,
      'knit',
      (a, v) => {
        const stripe = Math.abs(Math.atan2(Math.sin(a - s * 1.18), Math.cos(a - s * 1.18)))
        return stripe < 0.094
          ? frost
          : stripe < 0.143
            ? 0xb3a5a1
            : tint(ink, 0x343453, 0.49 + 0.35 * Math.sin(a * 3.7 + v)).multiplyScalar(
                (1 - 0.7 * smooth(v, 0.51, 1)) * (1 - 0.42 * smooth(-s * Math.sin(a), 0.31, 0.86))
              )
      },
      [
        [-21, 48, 59],
        [-20, 59, 66],
        [-14, 63, 67],
        [6, 64.11, 68],
        [36, 66, 72],
        [61, 65, 70],
        [77, 64, 60],
        [82, 59, 52]
      ],
      { n: 81, warp, tex: [345, 144] }
    )
    revolve(
      cuff,
      'knit',
      0x343151,
      [
        [-12.4, 63.3, 68],
        [-10.9, 63.76, 69],
        [-9.59, 63.37, 68]
      ],
      { n: 45, m: 4, warp }
    )
  }
  sealLoose(pants)
}

function jersey(root, a) {
  const { base: teal, dark: seagreen } = a.shirt
  const g = group(root, 1, 264, 6)
  g.rotation.z = -0.151
  const warp = (p, a, v) => {
    const off = Math.cos(a * 7.14 - v * 4) * 1.84 + 1.26 * Math.sin(a * 10.14 + v * 13.7)
    p[0] += off * Math.sin(a)
    p[2] += off * Math.cos(a)
    p[1] += 1.79 * Math.sin(a * 3.43) + 0.76 * Math.sin(a * 8)
    const aperture = Math.max(0, 1 - Math.abs(a) / 0.666)
    p[1] -= aperture * 33 * smooth(v, 0.525, 0.901)
  }
  const shirtColor = (a, v, x, y, z) => {
    const stripe = Math.abs(Math.abs(a) - 1.28)
    const binding = v > 0.896 || (v > 0.628 && Math.abs(a) > 0.98)
    const folds = 0.132 * Math.sin(a * 9 + v * 3) + 0.088 * Math.sin(v * 31 + a * 4)
    const c =
      binding || stripe < 0.061
        ? color(0xfff8f2)
        : tint(seagreen, teal, 0.48 + Math.sin(a * 3 + v * 7) * 0.22 + v * 0.21 + folds)
    return c.multiplyScalar(
      (1 - 0.315 * smooth(v + 0.12 * Math.sin(a), 0.72, 1)) * (0.79 + 0.28 * smooth(v, 0, 0.5) + folds)
    )
  }
  revolve(
    g,
    'knit',
    shirtColor,
    [
      [-2, 89, 72],
      [1, 98, 78],
      [9, 99, 77],
      [18, 96, 76],
      [24, 92, 71],
      [42, 94, 73],
      [62, 89, 73],
      [107, 86, 72],
      [134, 89, 69],
      [153, 86, 67],
      [169, 80, 66],
      [178, 75, 64],
      [181, 69, 62]
    ],
    { warp, n: 94, m: 48, tex: [562, 213] }
  )
  for (const y of [7, 11])
    revolve(
      g,
      'knit',
      seagreen,
      [
        [y - 0.93, 99, 78],
        [y, 100, 79],
        [y + 0.91, 99, 78]
      ],
      {
        m: 5,
        warp(p, a) {
          warp(p, a, 0.153)
        }
      }
    )
  bead(g, 'fur', (x, y, z) => tint(a.shade, a.fur, smooth(-y, 0.041, 0.71)), 19, 189, -5, 50, 66, 52, 34)
  sew(g)
  let one
  const setNumber = (value) => {
    const number = String(value)
    if (one) dispose(one)
    one = lettering(
      g,
      number,
      a.shirt.ink,
      1,
      79,
      76,
      number.length === 2 ? 109 : number === '1' ? 47 : 63,
      number.length === 2 ? 72 : 83
    )
    const geo = one.geometry,
      attr = geo.attributes.position
    for (let i = 0; i < attr.count; i++) {
      const x = attr.getX(i)
      attr.setZ(i, attr.getZ(i) - x * x * 0.0047)
      attr.setX(i, x - attr.getY(i) * 0.204)
    }
    geo.computeVertexNormals()
    one.castShadow = true
  }
  setNumber(a.number)
  return setNumber
}
function sealLoose(g) {
  sew(g)
  // Metals/shadow patches and other non-textile pieces retain their finish.
  seal(g, true)
}
function arms(root, a) {
  const orange = a.fur,
    seagreen = a.shirt.dark,
    coat = a.fluffy ? 'fur' : a.hard ? 'silk' : 'plain'
  const low = a.human ? a.fur : a.shade
  const left = group(root)
  const raised = sweep(
    left,
    coat,
    orange,
    [
      [-15, 405, -9, 37],
      [-48, 419, -6, 35],
      [-106, 446, 6, 31.91],
      [-133, 470, 16, 29.73],
      [-158, 517, 43, 25.131]
    ],
    { n: 24, tex: 163 }
  )
  if (a.fluffy) pile(raised, 1874, 58, () => [-1, 0.6, 0, 5.5])
  stripe(left, 'knit', seagreen, [-133, 473, 17], [-160, 515, 43], 35.4, 31.52, 4.4)
  stripe(left, 'knit', frost, [-142.7, 487.9, 26.33], [-150, 499, 33.14], 35.33, 34.62, 2.1)
  const hand = group(left, -159, 541, 46)
  bead(hand, coat, orange, 0, -6, 0, 34, 40, 26, 31)
  sweep(
    hand,
    coat,
    orange,
    [
      [8, 3, -5, 15],
      [9, 47, -3, 14],
      [8.6, 78.2, 0, 13],
      [8.6, 86.92, 0, 7],
      [8.6, 88, 1, 0.25]
    ],
    { n: 22, m: 29, tex: 83 }
  )
  for (let i = 0; i < 3; i++) {
    const f = bead(
      hand,
      coat,
      (x, y, z) => tint(low, orange, 0.3 + 0.34 * y + 0.31 * z),
      -22 + 24 * i,
      [9, 16, 12][i],
      12 + 1.1 * i,
      15,
      19.14,
      15.64
    )
    f.rotation.z = -0.187 + i * 0.22
  }
  sweep(
    hand,
    coat,
    orange,
    [
      [-32, -11, 3, 9],
      [-28, 3, 24, 13.18],
      [-11, 10, 27.8, 13],
      [4, -1, 32, 11.6],
      [6, -7.4, 31, 9.56],
      [5, -11.8, 30.7, 0.4]
    ],
    { n: 19, tex: 71 }
  )
  const right = group(root)
  const arm = sweep(right, coat, (a, v) => tint(low, orange, Math.sin(v * Math.PI)), [
    [84, 413, -10, 36],
    [123, 398, 0, 34],
    [159, 376, 2, 31],
    [168, 359, 2, 28],
    [141, 316, 29, 26.37],
    [126, 291, 46, 22.29]
  ])
  if (a.fluffy) pile(arm, 1265, 44, () => [1, -0.4, 0, 5.2])
  stripe(right, 'knit', seagreen, [159, 348, 9], [136, 307, 39], 34.2, 35.4, 3.8)
  stripe(right, 'knit', frost, [151, 334, 19], [145, 323.3, 27.3], 35.81, 36.21, 1.41)
  const paw = group(right, 111, 290, 56)
  paw.rotation.z = -0.67
  bead(paw, coat, orange, 0, 0, 0, 30.83, 29.8, 26.27)
  bead(paw, coat, orange, -24, 3, 15, 12.5, 19.12, 11)
  for (let j = -1; j <= 1; j++) {
    const knuckle = bead(paw, coat, orange, j * 14.7, -14 + Math.abs(j) * 3, 12, 11.63, 17, 14)
    knuckle.rotation.z = j * 0.14
  }
  sew(left)
  sew(right)
}
function serve(root) {
  const spin = group(root, -150.4, 726, 46)
  const radius = 97.35
  const ball = volleyball(spin, true)
  ball.scale.setScalar(radius / BR)
  const loops = group(spin)
  loops.rotation.set(1.39, -0.07, -0.153)
  for (let j = 0; j < 2; j++) {
    const geo = new T.TorusGeometry(119 + j * 5, 1.77 - j * 0.66, 8, 72, j ? 2.4 : 4.1)
    const colors = []
    const uv = geo.attributes.uv
    for (let i = 0; i < uv.count; i++) {
      const k = Math.sin(uv.getX(i) * Math.PI) ** 0.781
      colors.push(1, 1, 0.932, (j ? 0.65 : 0.965) * k)
    }
    geo.setAttribute('color', new T.Float32BufferAttribute(colors, 4))
    const o = mesh(loops, geo, flat(0xffffff, { transparent: true, depthWrite: false, vertexColors: true }))
    o.renderOrder = 3
  }
  return (t) => {
    ball.rotation.set(0.248, t * 1.56 - 0.32, -0.34)
    for (const [i, arc] of loops.children.entries()) arc.rotation.z = t * 3.57 + 3.29 * i
  }
}
export function mascot(root, style) {
  const rig = group(root)
  rig.name = 'Hangtime • ' + style.name
  const bush = tail(rig, style)
  bush.position.set(37, 213, -36)
  const back = backpack(rig, style)
  back.position.set(12, 354, -70)
  legs(rig, style)
  const body = group(rig)
  arms(body, style)
  const setNumber = jersey(body, style)
  const spinning = serve(body)
  const mug = characterHead(body, style)
  const front = mug.head
  front.scale.setScalar(
    style.hard || ['moose', 'hare', 'cap', 'axolotl', 'orb'].includes(style.form) ? 0.977 : 1.055
  )
  shade(rig, 16, 0.81, 0, 656, 240, 0.354)
  return {
    rig,
    setNumber,
    pose(t, motion) {
      const phase = motion ? t : 0
      const breath = Math.sin(phase * 2.455)
      const look = Math.max(0, Math.sin(phase * 1.145 - 2.35)) ** 3
      body.position.y = 3.02 * breath
      bush.rotation.z = 0.129 * Math.sin(phase * 2.88) - 0.087
      back.rotation.x = 0.173 * Math.cos(phase * 6)
      bush.rotation.x = 0.21 * Math.cos(phase * 3.71)
      front.position.set(
        (['moose', 'axolotl', 'orb', 'cap'].includes(style.form) ? 127 : 112) + 1.78 * breath,
        564 + 1.5 * breath,
        6
      )
      front.rotation.set(
        0.142 - 0.031 * look,
        -0.168 - 0.124 * look,
        (style.form === 'moose' || style.form === 'cap' || style.form === 'hare' ? -0.195 : -0.36) +
          0.024 * breath,
        'YXZ'
      )
      spinning(phase)
      mug.animate(phase, look)
    }
  }
}
