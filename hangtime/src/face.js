import { T, TAU, group, flat, oval } from './kit.js'
import { clamp } from './sim.js'
import { ivory, cocoa, color, tint, sweep, bead, pile, revolve, surface, sew } from './plush.js'
import { markings, ears, crest, helmet, details } from './features.js'
const mix = T.MathUtils.lerp
const smooth = T.MathUtils.smoothstep
const sides = [-1, 1]
const syrup = 0x4d211b
function ear(head, s, a) {
  if (a.form !== 'fox' && a.form !== 'cat') return ears(head, s, a)
  const orange = a.fur
  const g = group(head, s * 94, 68, -14)
  if (a.form === 'cat') g.scale.set(0.95, 0.77, 1)
  g.rotation.z = -s * 0.271
  g.rotation.y = -s * 0.17
  const heights = (v) => Math.pow(Math.max(0, 1 - v), 0.61)
  const curve = (u, v, inside = 0) => {
    const a = (u - 0.5) * TAU,
      m = heights(v)
    const x = Math.sin(a) * 72 * m + s * 16 * v * v,
      z = Math.cos(a) * 42 * m - 13 * v * v
    return [x, -31 + 193 * v, z + inside]
  }
  const pinna = surface(
    g,
    'fur',
    56,
    46,
    (u, v) => {
      const p = curve(u, v)
      const f = smooth(v + 0.047 * Math.sin(u * 27), 0.54, 0.77)
      return [p, tint(orange, a.mark, f), [u * 333, v * 160]]
    },
    { wrap: true }
  )
  const peach = surface(g, 'fur', 44, 24, (u, v) => {
    const t = v * 0.852
    const turn = (u - 0.5) * 0.316 * (1 - Math.pow(v, 3))
    const p = curve(0.5 + turn, t, 2.72)
    const rim = Math.max(Math.abs(u - 0.5) * 2, v * 0.87)
    const c = tint(0xffc5aa, 0xfff2df, v * 0.96)
    return [p, c.lerp(color(0x642a26), smooth(rim, 0.79, 1)), [u * 104, v * 146]]
  })
  pile(pinna, 1728, 98 + s, (p, n) => (n.z < -0.24 ? null : [s * 0.39, 1, 0, 8, 1]))
  pile(peach, 760, 63, () => [0, 1, 0.33, 7, 1.1])
  for (const i of [-1, 0, 1]) {
    const x = i * 12
    sweep(
      g,
      'fur',
      ivory,
      [
        [x, 5, 29, 16],
        [x, 29, 37, 11],
        [x + 11 * i, 56 + 9 * (1 - Math.abs(i)), 36, 0.35]
      ],
      { n: 13, m: 10 }
    )
  }
  return g
}

function eye(head, s, a) {
  const base = group(head, s * 72, 11.6, 103)
  base.rotation.y = 0.326 * s
  base.rotation.z = 0.043 * s
  const rig = group(base)
  bead(rig, 'plain', 0x653020, 0, 2, -5, 40.2, 37, 16, 34)
  bead(rig, 'plain', 0x2c1620, 0, 2.8, 1, 39.98, 35.3, 17.23, 40)
  bead(
    rig,
    'plain',
    (x, y) => tint(0xf7e7df, 0xffffff, 1 - Math.abs(y)),
    0,
    -0.2,
    4,
    37.379,
    33.66,
    19.614,
    48
  )
  const iris = group(rig, -s * 9.3, -1, 14.42)
  iris.rotation.y = -0.155 * s
  bead(iris, 'pupil', 0x1d0c12, 0, 0, 0, 23.75, 28.244, 12.33, 42)
  bead(
    iris,
    'pupil',
    (x, y) => tint(0x230f15, a.iris, smooth(-y, -0.1, 1)),
    0,
    0.13,
    1.8,
    22.284,
    26.37,
    11.588,
    44
  )
  bead(iris, 'pupil', 0x150e1b, 0, 0.72, 6, 18.7, 22.61, 10.337, 46)
  oval(iris, flat(0xffffff), -6.55, 12.41, 14.881, 4.376, 4.888, 2.176, 20)
  oval(iris, flat(0xfffff2), 1.16, 15.86, 14.931, 1.851, 1.579, 1.2, 14)
  oval(iris, flat(0xffdea8), 9.61, -15.2, 11.867, 1.169, 1.478, 0.76, 12)
  if (a.form === 'orb') {
    base.position.set(0, 9, 113)
    base.rotation.set(0, 0, 0)
    base.scale.set(1.62, 1.47, 1.1)
  } else if (a.form === 'scout') {
    base.scale.set(1.12, 1.2, 1.14)
    base.rotation.z = s * 0.23
  }
  const arch = group(head, s * 61, 57.3, 105)
  if (a.form === 'orb') arch.visible = false
  arch.rotation.y = 0.27 * s
  sweep(
    arch,
    'fur',
    a.human ? a.mark : cocoa,
    [
      [-32 * s, -10, 1, 0.18],
      [-28 * s, -9, 4, 5.18],
      [-20 * s, -7.7, 5.1, 6.39],
      [4 * s, 4, 6.23, 6.477],
      [18 * s, 7, 5, 4.79],
      [30 * s, 3.6, 4, 0.3]
    ],
    { n: 16, m: 24, tex: 30 }
  )
  sew(rig)
  sew(arch)
  return (t, blink, look) => {
    rig.scale.y = blink
    base.position.y = 10.45 + 1.47 * blink
    arch.position.y = 55 + 2.44 * Math.sin(t * 1.747 + s * 0.56) + s * 2.6 * look
    iris.position.x = -s * 11.8 - look * 3
    iris.position.y = 0.5 + look * 4
  }
}

const atY = (y) => {
  const h = clamp((y + 2) / (y > 0 ? 126 : 139), -0.999, 0.999)
  const ray = Math.sqrt(1 - h * h)
  const w = 162.233 * ray ** 0.795 * (1 - 0.144 * h)
  const d = (117.7 - 5 * h) * ray ** 0.901 + 5 * Math.exp(-((y + 24) ** 2) / 900)
  return [w, d]
}
function faceZ(x, y) {
  const [w, d] = atY(y)
  return (
    d * Math.sqrt(Math.max(0.01, 1 - (x / w) ** 2)) +
    Math.exp(-((Math.abs(x) - 71) ** 2) / 1248) * smooth(y, -93, -22) * smooth(-y, 2, 12) * 25.5
  )
}
function mask(head, style) {
  const orange = style.fur
  const finish = style.fluffy ? 'fur' : style.human ? 'plain' : 'silk'
  const tapered = ['fox', 'cat', 'redpanda', 'tiger'].includes(style.form)
  const fur = (light) =>
    surface(
      head,
      finish,
      116,
      style.fluffy ? 42 : 84,
      (u, v) => {
        const a = (u - 0.5) * TAU,
          s = Math.sin(a),
          c = Math.cos(a)
        const y0 = -10.7 - 1.34 * Math.sin(a * 2) ** 2 + 1.4 * Math.cos(7 * a) - 6 * Math.max(-c, 0)
        const y = !style.fluffy ? mix(-140.99, 123.99, v) : light ? mix(-140.99, y0, v) : mix(y0, 123.99, v)
        const [w, d] = atY(y)
        const puff = Math.exp(-((y + 38) ** 2) / 1548) * s ** 6
        const x = w * s + (tapered ? 24 : 5) * s * puff
        const blush =
          Math.exp(-((Math.abs(x) - 71) ** 2) / 1248) *
          smooth(y, -93, -22) *
          smooth(-y, 2, 12) *
          smooth(c, 0, 0.48)
        const z = d * c + blush * 24
        const shade = light
          ? 1 - 0.15 * (1 - v) ** 2
          : 1 - 0.282 * smooth(y, 59, 95) * (1 - smooth(y, 103, 125))
        const warm = style.form === 'fox' ? 0xffe1be : color(style.chin, 0.75)
        const rear = ['bear', 'panda', 'human', 'hare', 'cap'].includes(style.form)
          ? color(style.fur, 0.8)
          : style.shade
        const tone = light
          ? tint(warm, style.chin, smooth(c, -0.25, 0.53))
          : tint(rear, orange, smooth(c, -0.69, 0.72))
        if (!style.fluffy || style.form === 'bee') {
          const blend = smooth(-y, 8, 68) * smooth(c, -0.48, 0.58)
          tone.copy(tint(rear, orange, smooth(c, -0.69, 0.72))).lerp(color(style.chin), blend)
        }
        markings(style, tone, x, y, z, a)
        if (!light) {
          const socket = Math.max(0, 1 - Math.hypot((Math.abs(x) - 70) / 52, (y - 4) / 53))
          tone.multiplyScalar(1 - 0.49 * socket * smooth(c, 0.2, 0.78))
        }
        const flow = 1.45 * Math.cos(a * 3.44 + y * 0.021) + Math.sin(a * 2.14) * y * 0.21
        return [[x, y, z], tone.multiplyScalar(shade), [u * 977 + flow, y]]
      },
      { wrap: true }
    )
  const top = fur(false)
  if (!style.fluffy) return
  const bottom = fur(true)
  pile(top, 6154, 167, (p, n) => {
    if (n.z < -0.1 || p.y > 108 || (p.z > 63 && p.y < 56 && Math.abs(p.x) > 21 && Math.abs(p.x) < 114))
      return null
    return [p.x * 0.008, -0.57, 0, Math.abs(p.x) > 125 ? 9 : 4, 1.02]
  })
  pile(bottom, 6517, 184, (p, n) => {
    if (n.z < -0.17 || (p.z > 83 && Math.abs(p.x) < 64)) return null
    return [p.x * 0.008, -0.68, 0, Math.abs(p.x) > 125 ? 10 : 5.79, 1.35]
  })
  if (!tapered) return
  for (const s of sides) {
    for (let j = 0; j < 3; j++) {
      const extendsTo = [195, 199, 188][j],
        y = -12 - 21 * j
      const piece = sweep(
        head,
        'fur',
        j === 0 ? orange : style.chin,
        [
          [s * 126, y - 8, 29, 23],
          [s * 151, y - 3, 21, 22],
          [s * 174, y + 2, 14, 12],
          [s * extendsTo, y + 12, 10, 0.67]
        ],
        { n: 20, m: 14 }
      )
      pile(piece, 405, 130 + 8 * j + s, () => [s, 0.38, 0, 9.5])
    }
  }
}
function smile(head, a) {
  function sample(u, v) {
    const a = (2 * u - 1) * 0.9992,
      x = 49 * a
    const cap = Math.sqrt(1 - a * a)
    const hi = -30.5 - 5 * cap,
      lo = -30.5 - 72 * cap ** 1.52
    const y = mix(lo, hi, v)
    return [x, y, faceZ(x, y) + 3.8]
  }
  surface(head, 'plain', 58, 20, (u, v) => {
    const [x, y, z] = sample(u, v)
    const c = tint(0x6e1b21, 0x230814, v)
    return [[x, y, z], c.multiplyScalar(0.57 + 0.51 * Math.sin(Math.PI * u))]
  })
  surface(head, 'plain', 52, 16, (u, v) => {
    const a = u * 2 - 1
    const x = 30.75 * a,
      y = mix(-102 + 21.43 * a * a, -67.3 - 14.6 * a ** 4 - 1.24 * Math.cos(7 * a), v)
    const c = tint(0xff8281, 0xde393b, Math.abs(a) * 0.71 + smooth(y, -101, -73) * 0.23)
    const k = (1 - a * a) * Math.sin(v * Math.PI)
    return [[x, y, faceZ(x, y) + 5 + k * 1.07], c.multiplyScalar(1.18 + 0.46 * k)]
  })
  if (a.human) {
    bead(head, 'plain', (x, y) => tint(a.shade, a.fur, 0.62 + 0.32 * y), 0, -12, 121, 13, 12, 10, 30)
    return
  }
  if (!a.fluffy || a.form === 'bee') return
  // Rounded snout, a twin muzzle, an embroidered line and a gloss on the nose.
  for (const s of sides) {
    const cheek = bead(
      head,
      'fur',
      (x, y) => tint(color(a.chin, 0.61), a.chin, smooth(y, -1, 0.5)),
      s * 19.58,
      -27.3,
      117.75,
      25.49,
      16.88,
      19.13,
      36
    )
    cheek.rotation.z = 0.145 * s
    cheek.rotation.y = 0.167 * s
    for (const [x, y] of [
      [11, -1],
      [3, -5],
      [12, -7]
    ])
      bead(head, 'plain', 0xca8d70, s * (19 + x), y - 24.5, 134.4, 1.2, 1.09, 1, 10)
  }
  sweep(
    head,
    'plain',
    syrup,
    [
      [0, -22, 137, 1.8],
      [0, -36.8, 134, 1.3],
      [0, -42, 126, 0.1]
    ],
    { n: 9 }
  )
  const tip = group(head, 0, -14.9, 139.7)
  if (a.form === 'moose') tip.scale.set(2.39, 1.84, 1.29)
  if (a.form === 'bear' || a.form === 'panda') tip.scale.setScalar(1.22)
  revolve(tip, 'pupil', ['hare', 'cat'].includes(a.form) ? 0xfa7483 : 0x26161b, [
    [-13, 1, 3],
    [-10, 9.25, 6],
    [-6, 15.2, 8.4],
    [1, 19.3, 10.6],
    [6, 16, 9.58],
    [9.84, 7, 6.251],
    [10.88, 0.24, 1]
  ])
  const gleam = oval(tip, flat(0xfff6ed), -6.1, 5.1, 9.786, 3.76, 1.27, 0.78, 16)
  gleam.rotation.z = 0.2
  for (const s of sides) {
    const nostril = bead(tip, 'plain', 0x140a13, s * 11.25, -2.53, 7.88, 2.11, 1.71, 1, 15)
    nostril.rotation.y = s * 0.33
  }
}

function headband(head, a) {
  const { shirt } = a
  const band = revolve(
    head,
    'knit',
    (a, v) => tint(shirt.dark, shirt.base, 0.17 + 0.83 * Math.sin(Math.PI * v)),
    [
      [66, 145, 93],
      [62, 155, 103],
      [63, 162, 107],
      [66, 164, 109],
      [70, 165, 111],
      [77, 164, 110],
      [86, 161, 107],
      [95, 157, 105],
      [99, 154, 103],
      [101, 151, 100],
      [101, 134, 91]
    ],
    {
      n: 82,
      tex: [620, 72],
      warp(p, a, v) {
        p[1] += 17.23 * Math.cos(a * 2) - 5.1 + 1.25 * Math.cos(a * 3 + v * 6)
      }
    }
  )
  pile(band, 1223, 43, (p, n) => (n.z < 0 ? null : [0.4, 0.59, 0, 3, 1]))
  // Twin lines of edge binding, raised just off the knit.
  for (const [y, w, d, c] of [
    [65, 164, 109, shirt.dark],
    [96, 157, 105, shirt.trim]
  ]) {
    surface(
      head,
      'knit',
      72,
      6,
      (u, v) => {
        const a = (u - 0.5) * TAU,
          b = TAU * v
        return [
          [
            Math.sin(a) * (w + Math.cos(b) * 1.471),
            y + 17.21 * Math.cos(a * 2) - 5.1 + Math.sin(b) * 1.5,
            Math.cos(a) * (d + Math.cos(b) * 1.25)
          ],
          c
        ]
      },
      { wrap: true }
    )
  }
}
export function characterHead(root, style) {
  const head = group(root)
  head.name = style.name + ' • face'
  const shell = group(head)
  let ears = [],
    eyes = [],
    visor
  if (style.hard) {
    visor = helmet(head, style)
  } else {
    mask(shell, style)
    ears = sides.map((s) => ear(head, s, style))
    eyes = (style.form === 'orb' ? [0] : sides).map((s) => eye(head, s, style))
    smile(shell, style)
    details(shell, style, faceZ)
    if (!['cap', 'orb'].includes(style.form)) headband(shell, style)
    crest(shell, style)
    sew(shell)
    for (const e of ears) sew(e)
  }
  return {
    head,
    animate(t, look) {
      const phase = t % 5.92
      const blink = 1 - 0.966 * Math.max(0, 1 - Math.abs(phase - 2.36) * 11, 1 - Math.abs(phase - 5.19) * 12)
      if (visor) visor(blink)
      for (const eye of eyes) eye(t, blink, look)
      for (let i = 0; i < ears.length; i++) {
        if (style.human) continue
        const wave = Math.max(0, 1 - Math.abs(phase - 0.79 - i * 0.19) * 2)
        const tilt =
          style.form === 'moose' ? 0.04 : style.form === 'axolotl' ? 0 : style.form === 'hare' ? 0.155 : 0.272
        ears[i].rotation.z = -sides[i] * (tilt + 0.118 * wave + 0.032 * Math.sin(t * 2.73 + 0.65 * i))
        ears[i].rotation.x = -0.047 - 0.122 * wave
      }
    }
  }
}
