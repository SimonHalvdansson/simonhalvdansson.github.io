import { T, box, pipe, flat, mesh, group, canvasTexture, TAU } from './kit.js'
import { seal, metal, slab, face, rounded, label, grad, torus, disk, small, halo } from './detail.js'
import pictures from '../assets/posts.webp'

// Both displays run from the local rally. These are fictional articles, never
// network requests. Their palettes, density, nesting and action rows are
// inspired by Harmonic's Play Store gallery and the author's 3.0 article.
const sky = '#eff2ff',
  ink = '#181931',
  paper = '#fffbef',
  blue = '#31448b'
function circle(p, x, y, r, c) {
  p.fillStyle = c
  p.beginPath()
  p.arc(x, y, r, 0, TAU)
  p.fill()
}
function line(p, c, w, ...points) {
  p.strokeStyle = c
  p.lineWidth = w
  p.lineJoin = p.lineCap = 'round'
  p.beginPath()
  for (const [x, y] of points) p.lineTo(x, y)
  p.stroke()
}
function bubble(p, x, y, c, s) {
  p.save()
  p.translate(x, y)
  p.scale(s, s)
  rounded(p, -20, -13, 40, 27, 7, c)
  p.beginPath()
  p.moveTo(-12, 10)
  p.lineTo(-12, 23)
  p.lineTo(3, 10)
  p.fill()
  p.restore()
}
function arrow(p, x, y, c, s) {
  p.save()
  p.translate(x, y)
  p.scale(s, s)
  p.fillStyle = c
  p.beginPath()
  for (const [a, b] of [
    [0, -26],
    [24, 2],
    [11, 2],
    [11, 23],
    [-11, 23],
    [-11, 2],
    [-24, 2]
  ])
    p.lineTo(a, b)
  p.closePath()
  p.fill()
  p.restore()
}
function thumbnail(p, img, id, x, y, w, h, r) {
  p.save()
  rounded(p, x, y, w, h, r, '#4a367c')
  p.clip()
  if (img.complete && img.naturalWidth) {
    const a = img.naturalWidth / 2,
      b = img.naturalHeight / 2,
      ratio = Math.max(w / (a - 8), h / (b - 8))
    p.drawImage(
      img,
      a * (id % 2) + 4,
      b * Math.floor(id / 2) + 4,
      a - 8,
      b - 8,
      x + (w - (a - 8) * ratio) / 2,
      y + (h - (b - 8) * ratio) / 2,
      (a - 8) * ratio,
      (b - 8) * ratio
    )
  }
  p.restore()
}
function phoneFace(ctx, mode, img, game) {
  const p = ctx,
    dark = mode === 1
  const darkBase = '#14112c',
    text = dark ? sky : ink
  const hits = game?.ball.hits || 0,
    rounds = game?.rallies || 0
  p.fillStyle = dark ? grad(p, 0, 0, 0, 1024, darkBase, '#262043') : '#faf7f6'
  p.fillRect(0, 0, 544, 1024)
  // Status bar sits around an actual recessed piece of glass on the phone body.
  label(p, '9:41', 48, 43, 24, text, 'left', 700)
  for (let i = 0; i < 4; i++) rounded(p, 397 + 9 * i, 47 - i * 4, 6, 5 + i * 4, 2, text)
  rounded(p, 451, 32, 39, 19, 6, text)
  rounded(p, 493, 38, 4, 8, 1, text)
  rounded(p, 454, 35, 33, 13, 4, dark ? darkBase : paper)
  rounded(p, 456, 37, 26, 9, 2, text)
  if (!dark) {
    for (let y = 0; y < 3; y++) rounded(p, 37, 111 + y * 13, 39, 5, 2, ink)
    label(p, 'Harmonic', 100, 130, 67, ink, 'left', 770, 336)
    p.strokeStyle = ink
    p.lineWidth = 6
    p.beginPath()
    p.arc(470, 124, 15, 0, TAU)
    p.stroke()
    line(p, ink, 7, [480, 136], [495, 151])
    const cards = [
      ['Seeing sound', 'with Fourier', 'simonhalvdansson', 1, '#ffdac2'],
      ['Ask HN', 'Why do we dive?', 'physics', 2, '#c6dcff'],
      ['Show HN', 'Lund on water', 'sjönsjön', 3, '#eddef6']
    ]
    for (let i = 0; i < 3; i++) {
      const [title, sub, by, id, c] = cards[i],
        y = 201 + i * 235
      rounded(p, 15, y, 514, 223, 28, c)
      thumbnail(p, img, id, 32, y + 26, 143, 156, 23)
      label(p, title, 194, y + 46, 37, ink, 'left', 780, 311)
      label(p, sub, 194, y + 91, 32, ink, 'left', 690, 306)
      label(p, by, 194, y + 132, 20, '#524563', 'left', 470)
      arrow(p, 207, y + 180, i === 2 ? '#db5512' : blue, 0.546)
      label(p, String([317, 120, 42][i] + (i === 2 ? rounds : 0)), 228, y + 183, 23, blue, 'left', 680)
      bubble(p, 317, y + 180, blue, 0.59)
      label(p, String([13, 61, 26][i]), 336, y + 183, 22, blue, 'left', 680)
      circle(p, 467, y + 178, 28, i === 2 ? '#ff8059' : '#729ee1')
      line(p, paper, 4, [457, y + 184], [469, y + 171], [478, y + 181])
      line(p, paper, 4, [469, y + 175], [469, y + 190])
    }
    rounded(p, 19, 919, 506, 72, 36, '#e8e4f2')
    rounded(p, 39, 930, 111, 51, 25, '#c4ccf5')
    for (let i = 0; i < 3; i++) rounded(p, 72, 940 + i * 12, 45, 6, 2, ink)
    bubble(p, 212, 954, ink, 0.78)
    arrow(p, 328, 954, ink, 0.73)
    for (let x of [431, 445, 459]) circle(p, x, 954, 5, ink)
  } else {
    arrow(p, 63, 134, '#ff8122', 1.085)
    label(p, 'Ask HN', 113, 132, 68, sky, 'left', 710)
    for (let i = 0; i < 3; i++) circle(p, 440 + i * 20, 134, 5, sky)
    thumbnail(p, img, 0, 23, 201, 498, 292, 34)
    label(p, 'Was that in?', 37, 556, 60, sky, 'left', 760, 464)
    label(
      p,
      (game?.best || 0) + ' best rally    •    ' + rounds + ' points played',
      39,
      620,
      26,
      '#f4c399',
      'left',
      540,
      465
    )
    const comments = [
      ['netcode', 'I saw it land.'],
      ['fox_1', 'On my screen?'],
      ['umpire', hits + ' touch' + (hits === 1 ? '' : 'es') + ' so far.']
    ]
    comments.forEach(([user, words], i) => {
      const x = 45 + i * 46,
        y = 684 + i * 97
      if (i) line(p, ['', '#74e2ff', '#ff99b6'][i], 6, [x - 29, y - 11], [x - 29, 956])
      arrow(p, x + 13, y + 15, '#ff8420', 0.55)
      label(p, user, x + 46, y, 21, '#e1abff', 'left', 600)
      label(p, words, x + 46, y + 41, 33, sky, 'left', 560, 430 - 46 * i)
    })
  }
  rounded(p, 198, 1003, 148, 8, 4, text)
}
function device(still, root, mode, img, animate) {
  const s = mode ? 1 : -1,
    x = s * 11.46,
    z = -5.078
  const g = group(root, x, 0.017, z)
  g.rotation.y = -s * 0.619
  const neon = mode ? 0xff72df : 0x89faff,
    glossy = metal(mode ? 'chrome' : 'copper'),
    black = metal('steel')
  const base = group(root, x, -0.57, z)
  disk(base, glossy, 0, 0.28, 0, 3.728, 0.46, 52)
  disk(base, 0x271334, 0, 0.532, 0, 3.66, 0.134, 52)
  for (let i = 0; i < 4; i++) {
    const r = 3.584 - i * 0.277
    torus(base, flat(i % 2 === 0 ? neon : 0x904eff), 0, 0.6, 0, r, 0.044, true, 56)
    for (let j = 0; j < 18; j++)
      halo(base, r * Math.cos((j * TAU) / 18), 0.617, r * Math.sin((j * TAU) / 18), neon, 1.32, 0.21)
  }
  seal(base)
  const shell = group(g, 0, 4.854, 0),
    ht = 9.337,
    w = 5.019
  shell.rotation.x = -0.121
  shell.rotation.z = -s * 0.059
  const frame = group(shell)
  slab(frame, glossy, 0, 0, 0, w + 0.293, ht + 0.321, 0.617, 0.725, 0.082)
  slab(frame, black, 0, 0, 0.262, w + 0.184, ht + 0.168, 0.178, 0.63, 0.062)
  slab(frame, 0x100d22, 0, 0, 0.333, w + 0.059, ht + 0.064, 0.074, 0.574, 0.035)
  for (const d of [-1, 1]) {
    for (const y of [-3.2, 3.019]) box(frame, 0x343056, d * (w / 2 + 0.151), y, 0, 0.015, 0.073, 0.441)
    const hs = d > 0 ? [1.15] : [0.64, 0.66]
    for (let j = 0; j < hs.length; j++)
      box(frame, glossy, d * (w / 2 + 0.175), 0.941 + j * 0.943, 0.016, 0.133, hs[j], 0.187, 0.05)
  }
  slab(frame, 0x090819, 0, 4.281, 0.405, 1.429, 0.344, 0.09, 0.168, 0.025)
  small(frame, 0x242540, 0.404, 4.281, 0.453, 0.105, 0.105, 0.02)
  small(frame, flat(0x6675a4), 0.38, 4.315, 0.479, 0.03)
  box(frame, 0x242a40, -0.139, 4.281, 0.45, 0.574, 0.054, 0.027, 0.011)
  // Rear cameras and inlaid wave mark stay visible when orbiting the court.
  slab(frame, mode ? 0x33264f : 0xf97446, 0, 0, -0.276, w + 0.138, ht + 0.114, 0.132, 0.681, 0.023)
  slab(frame, black, 1.111, 3.346, -0.377, 2.486, 2.122, 0.21, 0.472, 0.048)
  for (const [cx, cy] of [
    [1.694, 3.81],
    [0.694, 3.358],
    [1.694, 2.843]
  ]) {
    const lens = group(frame, cx, cy, -0.538)
    torus(lens, glossy, 0, 0, 0, 0.403, 0.063, false, 28)
    small(lens, 0x111227, 0, 0, -0.016, 0.389, 0.389, 0.13)
    torus(lens, flat(0x536ba1), 0, 0, -0.135, 0.241, 0.026, false, 23)
    small(lens, flat(0xb4d7ee), 0.099, 0.122, -0.141, 0.076, 0.088, 0.029)
  }
  small(frame, flat(0xfff3c4), 0.643, 4.016, -0.501, 0.157, 0.166, 0.049)
  small(frame, 0x84939f, 0.644, 2.719, -0.495, 0.087, 0.089, 0.033)
  for (const j of [-1, 1]) {
    const points = Array.from({ length: 40 }, (_, i) => [
      -1.401 + i * 0.072,
      0.298 * j + 0.391 * Math.sin((i * TAU) / 39 + 0.77 * j),
      -0.39
    ])
    pipe(frame, flat(j === 1 ? neon : 0xfff7df), points, 0.095, 34, 6)
  }
  for (let k = 0; k < 8; k++) box(frame, black, (k - 3.5) * 0.245, -4.713, -0.238, 0.074, 0.051, 0.162)
  for (const d of [-1, 1])
    for (let k = 0; k < 7; k++) halo(frame, d * 2.524, -3.841 + 1.33 * k, -0.12, neon, 1.09, 0.216)
  seal(frame)
  const map = canvasTexture(544, 1024, (p) => phoneFace(p, mode, img, null))
  const screen = face(shell, map, 0, 0, 0.376, w, ht, 0.566)
  const glare = canvasTexture(256, 512, (p, w, h) => {
    const a = p.createLinearGradient(0, 0, w, h)
    for (let [k, v] of [
      [0, 0.08],
      [0.37, 0],
      [0.5, 0.035],
      [0.505, 0.089],
      [0.539, 0],
      [1, 0.13]
    ])
      a.addColorStop(k, 'rgba(255,240,227,' + v + ')')
    p.fillStyle = a
    p.fillRect(0, 0, w, h)
  })
  face(shell, glare, 0, 0, 0.381, w, ht, 0.566, { transparent: true, depthWrite: false })
  let key = ''
  animate.push((t, level, fft, game, local, p) => {
    for (const item of [base, g]) {
      item.position.x = x - 3.879 * s * p
      item.position.z = z - 6.45 * p
      item.scale.setScalar(1 - 0.245 * p)
    }
    g.position.y = 0.057 + 0.075 * Math.sin(t * 1.45 + mode) - p * 0.133
    g.rotation.y = -s * (0.63 + 0.046 * Math.cos(0.867 * t + mode) - p * 0.293)
    const id = [img.complete && img.naturalWidth, game?.rallies, mode ? game?.ball.hits : 0].join('/')
    if (id !== key) {
      phoneFace(map.image.getContext('2d'), mode, img, game)
      map.needsUpdate = true
      key = id
    }
  })
}
function up(root, x, y, z, scale, animate) {
  const g = group(root, x, y, z),
    s = new T.Shape()
  const pts = [
    [-0.27, -0.7],
    [0.27, -0.7],
    [0.27, 0.02],
    [0.667, 0.02],
    [0, 0.722],
    [-0.667, 0.02],
    [-0.27, 0.02]
  ]
  s.moveTo(...pts[0])
  for (let a of pts.slice(1)) s.lineTo(...a)
  s.closePath()
  const geo = new T.ExtrudeGeometry(s, {
    depth: 0.18,
    bevelThickness: 0.066,
    bevelSize: 0.057,
    bevelSegments: 4
  })
  mesh(g, geo, 0xff7621)
  const wire = new T.EdgesGeometry(geo, 32)
  g.add(new T.LineSegments(wire, new T.LineBasicMaterial({ color: 0xffcf62 })))
  halo(g, 0, 0, -0.245, 0xff6429, 1.901, 0.35)
  seal(g)
  g.scale.setScalar(scale)
  animate.push((t, energy) => {
    g.rotation.y = -(x / 24) + 0.31 * Math.cos(t + x)
    g.position.y = y + Math.sin(2.12 * t + x) * 0.195 + 0.235 * energy
  })
}
function talk(root, x, y, z, animate) {
  const g = group(root, x, y, z)
  slab(g, flat(0x8d157e), 0, 0, 0, 1.99, 1.123, 0.23, 0.489, 0.067)
  const border = [
    [0.541, 0.57, 0.13],
    [0.963, 0.435, 0.13],
    [1.028, -0.111, 0.13],
    [0.88, -0.47, 0.13],
    [0.342, -0.571, 0.13],
    [-0.012, -0.58, 0.13],
    [-0.61, -0.89, 0.13],
    [-0.495, -0.571, 0.13],
    [-0.88, -0.445, 0.13],
    [-1, -0.12, 0.13],
    [-0.948, 0.415, 0.13],
    [-0.682, 0.545, 0.13],
    [0.541, 0.57, 0.13]
  ]
  pipe(g, flat(0xff9afa), border, 0.057, 55, 6)
  for (let q = -1; q <= 1; q++) small(g, flat(0xfff1ff), q * 0.42, 0, 0.21, 0.105)
  halo(g, 0, 0, -0.306, 0xfd24ff, 2.049, 0.767)
  g.rotation.y = -x / 23
  g.scale.setScalar(1.06)
  seal(g)
  animate.push((t) => {
    g.position.y = y + 0.211 * Math.sin(1.937 * t + x)
  })
}
export function forum(still, root, animate) {
  const img = new Image()
  img.src = pictures
  for (const i of [0, 1]) {
    const d = i ? 1 : -1
    device(still, root, i, img, animate)
    up(root, d * 5.36, 8.075, -13.684, 1.181, animate)
    up(root, d * 12.486, 7.51, -18.52, 0.901, animate)
    talk(root, d * 9.68, 9.09, -16.633, animate)
    const portal = group(root, d * 8.3, 3.146, -11.865)
    for (let k = 0; k < 5; k++) {
      const ring = torus(
        portal,
        flat(k % 2 === 0 ? 0x87faff : 0xff77e2),
        0,
        0,
        0,
        2.769 + k * 0.137,
        0.032,
        false,
        72
      )
      animate.push((t) => {
        ring.rotation.x = 0.43 + 0.33 * Math.cos(t * 0.526 + k * 0.433)
        ring.rotation.y = -d * (0.991 + 0.162 * k) + t * 0.168
      })
    }
  }
  // Two luminous sine traces suspended over centre court.
  const wave = group(root, 0, 9.565, -17.124)
  slab(wave, metal('copper'), 0, 0, 0, 4.369, 1.964, 0.346, 0.572, 0.103)
  slab(wave, flat(0xffab7b), 0, 0, 0.18, 4.177, 1.779, 0.188, 0.478, 0.063)
  for (const j of [-1, 1]) {
    const pts = []
    for (let k = 0; k <= 36; k++)
      pts.push([
        -1.639 + k * 0.091,
        0.085 * j + 0.409 * Math.sin((k * TAU) / 36 + (j > 0 ? 0 : -2.1)),
        0.315 + j * 0.023
      ])
    pipe(wave, flat(j === 1 ? 0x27ddfb : 0xfff4ef), pts, 0.085, 38)
  }
  halo(wave, 0, 0, -0.28, 0xff9564, 4.51, 0.361)
  seal(wave)
  animate.push((t) => {
    wave.position.y = 9.566 + Math.sin(t * 0.914) * 0.112
  })
}
