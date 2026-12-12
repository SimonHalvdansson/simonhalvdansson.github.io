// Pattern pieces shared by the lobby model, match rig and portraits.
import { group, TAU } from './kit.js'
import { bead, sweep, surface, revolve, tint, color, pile, sew } from './plush.js'
const sides = [-1, 1]
const smooth = (x, a, b) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)))
  return t * t * (3 - 2 * t)
}
const white = 0xfff9e7,
  midnight = 0x172339,
  gold = 0xffb517
const oval = (g, k, col, x, y, z, w, h, d, rz = 0, n = 25) => {
  const o = bead(g, k, col, x, y, z, w, h, d, n)
  o.rotation.z = rz
  return o
}
function dot(g, c, x, y, z, r, k = 'silk') {
  return bead(g, k, c, x, y, z, r, r, r, 18)
}
function ridge(g, k, col, points) {
  return sweep(g, k, col, points, { n: 15, m: 20 })
}
function coil(g, rx, rz, r, k, c) {
  surface(
    g,
    k,
    62,
    12,
    (u, v) => {
      const a = u * TAU,
        b = v * TAU
      return [
        [Math.sin(a) * (rx + r * Math.cos(b)), r * Math.sin(b), Math.cos(a) * (rz + r * Math.cos(b))],
        c,
        [a * rx, b * r]
      ]
    },
    { wrap: true }
  )
}

// Paint follows the actual curvature of the cheeks and the back of the
// head. Facial patches and stripes remain attached through every pose.
export function markings(a, tone, x, y, z, angle) {
  const { form, mark, chin, fur } = a
  const u = Math.abs(x),
    v = Math.abs(angle)
  const front = smooth(z, 0, 33)
  function paint(to, f) {
    if (f > 0) tone.lerp(color(to), Math.min(1, f))
  }
  if (form === 'panda' || form === 'redpanda') {
    const b = Math.hypot((u - 78 + y * 0.22) / 58, (y - 2) / 56)
    paint(mark, (1 - smooth(b, 0.91, 1.04)) * front)
    if (form === 'redpanda') {
      const tear = (1 - smooth(Math.abs(u - 85 - 0.33 * y), 11, 20)) * smooth(-y, 19, 26)
      paint(mark, tear * front)
      paint(white, front * (1 - smooth(Math.hypot((u - 78) / 38, (y - 53) / 14), 0.7, 1.13)))
    }
  } else if (form === 'tiger') {
    for (const [k, w, len, h] of [
      [0, 0.1, 52, 87],
      [0.86, 0.105, 35, 89],
      [1.32, 0.13, 60, 62],
      [1.91, 0.16, 74, 68],
      [2.54, 0.135, 56, 59],
      [3.14, 0.184, 94, 57]
    ]) {
      const t = (h - y) / len
      if (t < 0 || t >= 1) continue
      const stripe = Math.abs(v - k - (k > 0.2 && k < 3 ? Math.sin(t * 4) * 0.074 : 0))
      paint(mark, 1 - smooth(stripe, w * (1 - t * t), w * (1 - t * t) + 0.035))
    }
    for (const level of [-9, -32])
      paint(
        mark,
        (1 - smooth(Math.abs(y - level + 22 * (v - 1.01)), 3, 10)) *
          smooth(v, 0.74, 1.18) *
          (1 - smooth(v, 2.1, 2.8))
      )
  } else if (form === 'cat') {
    paint(chin, (1 - smooth(u + Math.max(y, -19) * 0.52, 13, 20)) * front)
  } else if (form === 'bee') {
    paint(mark, smooth(v, 1.02, 1.16) * (1 - smooth(v, 1.69, 1.74)) + smooth(v, 2.37, 2.42))
  } else if (form === 'moose') {
    paint(fur, 1 - smooth(Math.abs(y + 110), 0, 21))
  } else if (form === 'scout' || form === 'dragon' || form === 'drop' || form === 'axolotl') {
    for (const [rad, height, w] of [
      [1.34, 21, 12],
      [1.7, 5, 20],
      [2.12, 36, 16],
      [2.58, 9, 22],
      [Math.PI, 32, 14]
    ]) {
      const d = Math.hypot((v - rad) * 151, y - height) / w
      paint(mark, (1 - smooth(d, 0.69, 1.1)) * 0.46)
    }
  }
  return tone
}

export function ears(head, s, a) {
  const { form, fur, mark, chin, shade, shirt } = a
  const g = group(head, s * 103, 75, -23)
  g.rotation.y = -s * 0.145
  if (['panda', 'redpanda', 'tiger', 'bear'].includes(form)) {
    const c = ['panda', 'tiger'].includes(form) ? mark : form === 'redpanda' ? chin : fur
    const r = form === 'panda' ? 56 : form === 'redpanda' ? 59 : 48
    const h = form === 'redpanda' ? 67 : r
    const pinna = oval(g, 'fur', c, 0, 25, 0, r, h, 29)
    pile(pinna, 1360, 126 + s, () => [0.59 * s, 1, 0, 7])
    oval(
      g,
      'fur',
      form === 'tiger' ? 0xffdbbe : form === 'bear' ? 0xe29ca1 : 0x713b48,
      0,
      27,
      16,
      r * 0.71,
      h * 0.72,
      19
    )
    oval(g, 'fur', form === 'panda' ? 0x402744 : 0xffc1a4, 0, 23, 23, r * 0.52, h * 0.48, 15)
    oval(g, 'fur', form === 'panda' ? 0xcab8c9 : white, 0, 32, -25, r * 0.48, h * 0.5, 7)
  } else if (form === 'hare') {
    g.position.set(s * 74, 69, -19)
    const outer = oval(g, 'fur', fur, 0, 73, 0, 43, 100, 31)
    pile(outer, 1430, 141 + s, () => [0.15 * s, 0.96, 0, 7])
    oval(g, 'fur', 0xf08b94, 0, 79, 16, 28, 77, 21)
    oval(g, 'fur', 0xffb6ae, 0, 80, 21, 18, 64, 18)
    if (s === 1) {
      // One folded tip and a tiny double stripe on the other ear.
      oval(g, 'fur', fur, 22, 149, 11, 49, 25, 32, -0.49)
      oval(g, 'fur', fur, 52, 129, 16, 30, 21, 26, -0.78)
    } else for (const y of [101, 114]) oval(g, 'knit', shirt.base, 0, y, -20, 40, 5, 16, 0.06)
  } else if (form === 'moose') {
    g.position.set(s * 95, 79, -34)
    oval(g, 'fur', fur, 42 * s, 3, -1, 33, 65, 21, -s * 0.89)
    oval(g, 'fur', 0xde8171, 44 * s, 7, 11, 20, 49, 15, -s * 0.89)
    const horn = group(g, -35 * s, -17, -2)
    const wood = (v, t) => tint(0xae6543, 0xffd594, t)
    const line = (...pts) =>
      ridge(
        horn,
        'plain',
        wood,
        pts.map(([x, y, r]) => [s * x, y, -9, r])
      )
    line([0, 0, 14], [7, 52, 17], [34, 92, 21], [86, 104, 21], [123, 132, 14], [125, 149, 6], [123, 153, 0.2])
    line([31, 90, 14], [23, 117, 16], [21, 149, 10], [24, 158, 0.21])
    line([70, 97, 17], [73, 118, 18], [78, 162, 11], [81, 172, 0.21])
    oval(horn, 'plain', 0xedb16e, 68 * s, 107, -9, 44, 25, 15, 0.2 * s)
  } else if (form === 'axolotl') {
    g.position.set(s * 137, 11, -20)
    for (const j of [-1, 0, 1]) {
      const stalk = group(g, 2 * s, j * 39, 0)
      stalk.rotation.z = s * (j * 0.6 - 0.08)
      for (let i = 0; i < 4; i++)
        for (const side of sides) {
          const x = s * (16 + i * 13)
          ridge(stalk, 'silk', 0xff638f, [
            [x, 0, 0, 5],
            [x + s * 6, side * 17, 0, 6],
            [x + s * 13, side * 22, 0, 0.3]
          ])
        }
      ridge(stalk, 'silk', mark, [
        [0, 0, 0, 15],
        [40 * s, 2, 0, 11],
        [73 * s, 3, 0, 3],
        [80 * s, 4, 0, 0.3]
      ])
    }
  } else if (form === 'bee' || form === 'scout') {
    g.position.set(s * 57, 94, -8)
    ridge(g, 'silk', mark, [
      [0, -4, 0, 10],
      [5 * s, 40, 3, 7],
      [26 * s, 77, -5, 5]
    ])
    dot(g, form === 'bee' ? mark : 0xc7ff71, 26 * s, 79, -5, form === 'bee' ? 16 : 22)
    dot(g, white, 26 * s - 7, 86, 11, 4.5)
  } else if (form === 'dragon') {
    g.position.set(s * 91, 71, -14)
    ridge(g, 'plain', (u, v) => tint(0xff8439, 0xffea9e, v), [
      [0, -15, 0, 32],
      [2 * s, 32, -6, 28],
      [15 * s, 71, -21, 22],
      [1 * s, 115, -57, 2],
      [-1 * s, 117, -58, 0.4]
    ])
    for (let j = 0; j < 3; j++) {
      const fin = group(g, (42 - j * 3) * s, -29 * j - 35, 4)
      fin.rotation.z = -s * (0.68 + j * 0.26)
      oval(fin, 'silk', 0xc62d27, 0, 37, 0, 22, 52, 13)
      oval(fin, 'silk', 0xff9932, 0, 43, 6, 14, 41, 10)
    }
  } else if (a.human) {
    g.position.set(s * 156, -9, 8)
    oval(g, 'plain', fur, 0, 0, 0, 23, 32, 23)
    oval(g, 'plain', shade, 4 * s, 0, 13, 12, 20, 6)
    if (a.id === 'freja') dot(g, gold, s * 8, -25, 21, 9)
    else dot(g, white, s * 9, -25, 21, 6)
  }
  return g
}

function hair(head, a) {
  const { mark, id } = a
  const freja = id === 'freja'
  const cap = group(head, 0, 39, -9)
  const top = oval(cap, 'fur', mark, 0, 16, -28, 165, 118, 122, 0, 46)
  pile(top, 2560, 749, () => [0.22, -1, 0, 5.4])
  if (freja) {
    // Twisted bun held by an elastic band. Soft tapered locks wrap around
    // the bun. The plait along the side sways with the head.
    const bun = group(cap, 48, 129, -56)
    oval(bun, 'knit', a.shirt.base, 0, 2, 1, 59, 21, 58)
    oval(bun, 'fur', mark, 0, 42, -6, 69, 50, 65)
    for (let j = 0; j < 12; j++) {
      const arc = group(bun)
      arc.rotation.y = (j * TAU) / 12
      ridge(arc, 'fur', j % 3 === 1 ? 0xce5329 : 0xa53418, [
        [0, 0, 26, 7],
        [-10, 22, 60, 18],
        [-1, 58, 56, 19],
        [17, 77, 29, 17],
        [6, 82, 7, 9]
      ])
    }
    for (const s of sides) {
      for (let j = 0; j < 5; j++) {
        const t = group(cap)
        t.rotation.y = s * (0.24 + j * 0.364)
        ridge(t, 'fur', j % 2 === 0 ? 0xb83818 : 0xd94f22, [
          [0, 127, -37, 4],
          [s * 19, 106, 27, 24],
          [18 * s, 68, 75, 28],
          [42 * s, 41, 90, 14],
          [70 * s, 20, 87, 0.28]
        ])
      }
      ridge(cap, 'fur', mark, [
        [121 * s, 70, 0, 29],
        [151 * s, 4, 6, 18],
        [149 * s, -27, 27, 13],
        [126 * s, -67, 51, 0.49]
      ])
    }
    for (let j = 0; j < 7; j++)
      oval(
        cap,
        'fur',
        j % 2 ? 0x9f311c : 0xba3e1d,
        133 + 5 * Math.sin(j),
        -34 - 16 * j,
        -75,
        34 - j * 1.6,
        25,
        34 - j * 1.84,
        j % 2 ? 0.61 : -0.68
      )
    oval(cap, 'knit', a.shirt.base, 132, -144, -76, 21, 10, 22)
    oval(cap, 'fur', mark, 137, -165, -78, 18, 29, 16)
  } else {
    for (let j = 0; j < 4; j++) {
      const n = 17 - j * 3
      for (let i = 0; i < n; i++) {
        const t = (i * TAU) / n + j * 0.614
        const w = 1 - j * 0.177
        const r = 30 + 7 * Math.sin(i * 7.615 + j)
        const curl = oval(
          cap,
          'fur',
          i % 4 === 1 ? 0x41243a : 0x2b1c2b,
          Math.sin(t) * 134 * w,
          65 + j * 25 + 5 * Math.cos(t * 6.27),
          -29 + Math.cos(t) * 112 * w,
          r * 1.13,
          r,
          r,
          0.5 * t,
          18
        )
        pile(curl, 156, 113 * i + 25 * j, () => [0.43, 1, -0.32, 5.26])
      }
    }
    for (const s of sides)
      ridge(cap, 'fur', mark, [
        [127 * s, 57, 5, 28],
        [148 * s, 3, 2, 18],
        [146 * s, -27, 11, 6]
      ])
  }
  sew(cap)
}

function crown(head) {
  const hat = group(head, 7, 115, -4)
  hat.rotation.z = -0.104
  for (const y of [-4, 18]) coil(group(hat, 0, y, 0), 86, 65, 6, 'silk', gold)
  surface(
    hat,
    'silk',
    96,
    12,
    (u, v) => {
      const t = u * TAU,
        b = 0.5 + 0.5 * Math.cos(t * 6)
      const y = v * (47 + 42 * b ** 2)
      return [
        [(86 + y * 0.19) * Math.sin(t), y, (65 + y * 0.21) * Math.cos(t)],
        tint(0xff8d00, 0xffdf3f, 0.14 + 0.63 * v + 0.19 * Math.sin(t * 23))
      ]
    },
    { wrap: true }
  )
  for (let i = 0; i < 6; i++) {
    const t = (i * TAU) / 6
    dot(hat, 0xffd334, 102 * Math.sin(t), 89, 84 * Math.cos(t), 9)
    dot(hat, i % 2 ? 0x30d3e9 : 0xe82c78, 96 * Math.sin(t), 36, 74 * Math.cos(t), 12, 'pupil')
  }
}
function mushroom(head) {
  const hood = group(head, 0, 35, -13)
  const red = 0xe62139
  // Bell with a rolled rim, pale gills, and cream spots conforming to
  // the curve at every angle.
  const spots = [
    [0.25, 0.67, 0.14],
    [-0.58, 0.75, 0.144],
    [1.18, 0.62, 0.185],
    [-1.41, 0.6, 0.139],
    [0.61, 0.87, 0.081],
    [-0.07, 0.95, 0.084],
    [1.89, 0.8, 0.13],
    [2.35, 0.614, 0.154],
    [-2.34, 0.74, 0.18],
    [3.14, 0.659, 0.118],
    [-1.12, 0.91, 0.096]
  ]
  revolve(
    hood,
    'silk',
    (t, v) => {
      if (v < 0.32) return tint(0xffbc74, 0xffecd0, 0.3 + 0.21 * Math.sin(49 * t) + 0.47 * v)
      let spot = 0
      for (const [a, b, r] of spots) {
        const d = Math.atan2(Math.sin(t - a), Math.cos(t - a)) * (1 - v * 0.47)
        spot = Math.max(spot, 1 - smooth(Math.hypot(d, (v - b) * 1.64), r - 0.024, r + 0.022))
      }
      return tint(0xb60b34, red, Math.min(1, v * 1.6 - 0.41)).lerp(color(white), spot)
    },
    [
      [-2, 121, 75],
      [-7, 164, 112],
      [-5, 190, 139],
      [4, 202, 151],
      [23, 207, 156],
      [59, 193, 150],
      [101, 167, 130],
      [146, 122, 105],
      [173, 61, 60],
      [177, 0.5, 0.5]
    ],
    {
      n: 158,
      m: 61,
      warp: (p, t, v) => {
        p[1] += 25 * Math.cos(t) * (1 - v) + Math.sin(t * 4) * (1 - v) * 3
      }
    }
  )
}
export function crest(head, a) {
  const { form, mark, shirt } = a
  if (a.human) hair(head, a)
  else if (form === 'orb') {
    const hoop = group(head, 0, 111, -14)
    hoop.rotation.z = 0.178
    hoop.rotation.x = 0.14
    coil(hoop, 195, 148, 8, 'silk', 0xffb300)
    coil(hoop, 215, 159, 2.3, 'silk', 0xfff09c)
    dot(hoop, 0xff778d, 179, 0, 60, 22)
    dot(hoop, 0x56eae3, -138, 0, -103, 14)
    for (const s of sides) {
      const fin = group(head, s * 131, 19, -25)
      fin.rotation.z = -s * 1.02
      ridge(fin, 'silk', 0xb88eff, [
        [0, 0, 0, 29],
        [0, 39, 0, 31],
        [0, 76, 0, 12],
        [0, 89, -11, 0.5]
      ])
    }
  } else if (form === 'drop') crown(head)
  else if (form === 'cap') mushroom(head)
  else if (form === 'bud') {
    ridge(head, 'plain', mark, [
      [0, 105, 0, 13],
      [0, 132, 0, 14],
      [-10, 165, 0, 4]
    ])
    for (const s of sides) {
      const leaf = group(head, 0, 137, 0)
      leaf.rotation.z = -s * (s < 0 ? 0.69 : 1.21)
      const len = s < 0 ? 120 : 107
      ridge(leaf, 'silk', s < 0 ? 0x279b37 : 0x6dc93d, [
        [0, 0, 0, 4],
        [0, 32, 0, 26],
        [0, 63, -4, 35],
        [0, len, 12, 0.25]
      ]).scale.z = 0.49
      ridge(leaf, 'plain', 0xc6ed75, [
        [0, 1, 2, 3],
        [0, 33, 14, 3],
        [0, 62, 14, 2],
        [0, len - 15, 8, 0.18]
      ])
    }
  } else if (form === 'dragon') {
    for (let j = 0; j < 6; j++) {
      const fin = group(head)
      fin.rotation.x = -0.27 - j * 0.452
      oval(fin, 'silk', j % 2 ? 0xff9c27 : 0xffbf3b, 0, 125, 0, 26, 54, 36)
    }
  } else if (form === 'hare') {
    for (const side of sides)
      oval(head, 'fur', 0xffdadc, side * 96, -32, 99, 23, 11, 5, -side * 0.3).rotation.y = side * 0.53
  } else if (form === 'moose') {
    // Gold engineering badge.
    const emblem = group(head, -41, 82, 105)
    emblem.rotation.z = 0.19
    oval(emblem, 'silk', 0xffffe7, 0, 0, 0, 13, 13, 3)
    dot(emblem, shirt.base, 0, 0, 3, 7)
  }
}

function sparks(root, x, y, z, r) {
  oval(root, 'plain', white, x, y, z, r * 0.25, r, r * 0.14, 0.14)
  oval(root, 'plain', white, x, y, z, r * 0.86, r * 0.28, r * 0.13, 0.14)
}
export function helmet(head, a) {
  const { form, shirt } = a
  const space = form === 'space'
  const cap = group(head)
  // A superellipse keeps Pixel's LCD squared, with radiused corners. The
  // helmet dome and bands are distinct layers around a tinted face shield.
  const shell = (x, y, z, w, h, d, col, k = 'plain') => {
    const o = oval(cap, k, col, x, y, z, w, h, d, 0, 48)
    if (!space) {
      const p = o.geometry.attributes.position
      const fn = (x) => Math.sign(x) * Math.pow(Math.abs(x), 0.61)
      for (let i = 0; i < p.count; i++) p.setXYZ(i, fn(p.getX(i)), fn(p.getY(i)), fn(p.getZ(i)))
      o.geometry.computeVertexNormals()
    }
    return o
  }
  shell(0, 3, 0, 162, space ? 151 : 139, 130, 0xeff8ff, 'silk')
  shell(0, 2, -38, 159, space ? 142 : 135, 101, shirt.dark)
  shell(0, 2, -48, 154, space ? 137 : 124, 100, shirt.base)
  shell(0, 4, -59, 146, space ? 134 : 118, 98, 0xe7f3ff)
  shell(0, 0, 49, 152, space ? 130 : 106, 104, 0x1e2c4b)
  shell(0, 0, 56, 149, space ? 125 : 101, 104, space ? 0xffab28 : shirt.trim)
  shell(
    0,
    0,
    62,
    144,
    space ? 120 : 95,
    103,
    (x, y) => {
      const c = tint(0x182157, 0x050d2f, 0.31 + 0.52 * y)
      if (space) c.lerp(color(0x5d4bd8), smooth(-y, 0.29, 0.95))
      return c.lerp(color(0x497df6), smooth(y, 0.45, 1) * 0.74)
    },
    'silk'
  )
  for (const s of sides) {
    const x = s * 155
    oval(cap, 'silk', 0x2a3251, x, 1, -1, 25, 62, 57)
    oval(cap, 'silk', shirt.base, 170 * s, 1, -1, 24, 52, 50)
    oval(cap, 'plain', 0xe7f2f5, 187 * s, 1, -1, 13, 39, 37)
    oval(cap, 'pupil', shirt.trim, 196 * s, 1, -1, 9, 22, 21)
    if (space) {
      sparks(cap, s * 81, 54, 139, 12)
      dot(cap, white, s * 73, 38, 146, 3)
      dot(cap, 0xffd266, s * 108, 20, 133, 3)
    }
  }
  if (!space) {
    ridge(cap, 'silk', midnight, [
      [0, 116, 0, 10],
      [0, 182, 0, 5]
    ])
    oval(cap, 'silk', shirt.base, 0, 143, 0, 27, 11, 26)
    dot(cap, 0xff4d39, 0, 193, 0, 22, 'pupil')
    dot(cap, 0xffffff, -6, 201, 19, 4)
    for (let i = -1; i <= 1; i++) oval(cap, 'plain', midnight, i * 24, 1, -155, 7, 42, 7)
  } else {
    oval(cap, 'silk', shirt.base, 0, 133, 72, 46, 11, 9)
    const gleam = oval(cap, 'plain', 0x8cdffd, -56, 73, 135, 35, 7, 4, 0.31)
    gleam.rotation.y = -0.31
    for (let i = -1; i <= 1; i++) oval(cap, 'silk', 0xfea633, i * 31, 32, -154, 7, 44, 5, -0.3)
  }
  const eyes = sides.map((s) => {
    const eye = group(head, 56 * s, 4, 160)
    eye.rotation.y = s * 0.23
    const c = space ? 0xffebaf : 0x56fcf7
    oval(eye, 'plain', c, 0, 0, 0, space ? 16 : 13, 31, 6)
    dot(eye, white, -3, 12, 4, 6)
    return eye
  })
  ridge(head, 'plain', space ? 0xfff6cc : 0x6dfced, [
    [-23, -32, 161, 2],
    [-11, -42, 162, 4],
    [0, -44, 162, 4],
    [13, -41, 162, 4],
    [23, -33, 161, 2]
  ])
  sew(cap)
  return (blink) => {
    for (const e of eyes) e.scale.y = blink
  }
}

export function details(head, a, faceZ) {
  const { form, human } = a
  if (form === 'dragon') {
    for (const s of sides) oval(head, 'silk', 0x9d1e2c, 11 * s, -20, 125, 4, 7, 2, -0.33 * s)
    for (const s of sides)
      ridge(head, 'plain', white, [
        [s * 32, -33, 129, 6],
        [s * 32, -40, 132, 5],
        [s * 29, -52, 132, 0.21]
      ])
  }
  for (const s of sides) {
    if (human) {
      // Small freckles and a second, tilted sparkle earring.
      for (const [x, y, r] of [
        [68, -24, 2.8],
        [85, -19, 2.2],
        [74, -34, 1.6],
        [97, -25, 2.1]
      ]) {
        const z = faceZ(x, y)
        dot(head, a.id === 'freja' ? 0xb45832 : 0x6a302d, s * x, y, z + 1, r, 'plain')
      }
    } else if (form === 'cat' || form === 'tiger') {
      for (let j = 0; j < 3; j++) {
        const x = 90 * s,
          y = -28 - j * 11
        ridge(head, 'plain', form === 'cat' ? 0xffeee5 : 0x422336, [
          [x, y, faceZ(x, y) + 2, 1.91],
          [138 * s, y - 4, 90, 1.39],
          [192 * s, y + 6 - j * 12, 76, 0.26]
        ])
      }
    } else if (
      form === 'orb' ||
      form === 'drop' ||
      form === 'bud' ||
      form === 'axolotl' ||
      form === 'scout' ||
      form === 'cap' ||
      form === 'bee'
    ) {
      const cheek = oval(
        head,
        'silk',
        form === 'orb' || form === 'bud' ? 0xff8b9c : 0xff7580,
        s * 103,
        -37,
        faceZ(103, -37),
        20,
        10,
        5,
        s * 0.12
      )
      cheek.rotation.y = s * 0.67
      if (form !== 'bee') dot(head, white, s * 98, -34, faceZ(98, -34) + 4, 3, 'plain')
    }
  }
}
