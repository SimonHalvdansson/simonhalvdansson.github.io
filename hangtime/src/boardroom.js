import { T, group, box, cyl, pipe, flat, canvasTexture, TAU } from './kit.js'
import { rng, DT } from './sim.js'
import {
  metal,
  gold,
  seal,
  face,
  grad,
  label,
  rounded,
  halo,
  shade,
  disk,
  rock,
  small,
  torus,
  tube,
  shrub
} from './detail.js'
import { courtArt } from './art.js'

const midnight = 0x102733,
  emerald = 0x084d42,
  pine = 0x123735
// The graph is drawn at presentation resolution and uploaded only when a
// slide or a displayed number changes. No full-canvas updates during play.
function slide(p, index, left, right, total) {
  const w = 1152,
    h = 640
  p.clearRect(0, 0, w, h)
  p.fillStyle = grad(p, 0, h, w, 0, '#00251f', '#005239', '#003728')
  p.fillRect(0, 0, w, h)
  p.lineWidth = 1.5
  p.strokeStyle = '#79f3971b'
  p.beginPath()
  for (let i = 0; i < 25; i++) {
    p.moveTo(i * 51, 0)
    p.lineTo(i * 51, h)
    p.moveTo(0, i * 51)
    p.lineTo(w, i * 51)
  }
  p.stroke()
  const white = '#fffcf0',
    mint = '#73ffb9',
    lime = '#dbff75'
  const say = (text, x, y, size, c = white, weight = 820, max = w - 155) =>
    label(p, text, x, y, size, c, 'left', weight, max, true)
  function path(points, color, width) {
    p.strokeStyle = color
    p.lineWidth = width
    p.lineJoin = 'round'
    p.lineCap = 'round'
    p.beginPath()
    for (const [x, y] of points) p.lineTo(x, y)
    p.stroke()
  }
  function bars(vals, x, y, bw, gap, height) {
    for (let i = 0; i < vals.length; i++) {
      const d = vals[i] * height
      rounded(p, x + i * (bw + gap), y - d, bw, d, 5, grad(p, 0, y - d, 0, y, mint, '#119968'))
      rounded(p, x + i * (bw + gap), y - d, bw, 5, 2, '#caffec')
    }
  }
  if (index === 0) {
    say('Win more', 79, 115, 143)
    say('points.', 58, 261, 143)
    bars([0.055, 0.12, 0.21, 0.28, 0.36, 0.51, 0.69, 0.97], 310, 555, 82, 14, 295)
    p.save()
    p.shadowColor = mint
    p.shadowBlur = 19
    p.beginPath()
    p.moveTo(66, 516)
    p.bezierCurveTo(624, 486, 882, 319, 1041, 87)
    p.lineWidth = 12
    p.strokeStyle = mint
    p.stroke()
    path(
      [
        [987, 108],
        [1041, 87],
        [1036, 147]
      ],
      mint,
      13
    )
    p.restore()
  } else if (index === 1) {
    say('Growth–bounce matrix', 54, 76, 83, white, 760, 1050)
    const vals = ['Wild cards', 'Stars', 'Net losses', 'Cash cows']
    for (let i = 0; i < 4; i++) {
      const x = 67 + (i % 2) * 516,
        y = 153 + Math.floor(i / 2) * 201
      rounded(p, x, y, 499, 185, 7, ['#30725d', '#008558', '#144133', '#408960'][i])
      say(vals[i], x + 27, y + 92, 63, white, 740, 399)
      const q = x + 442
      p.fillStyle = lime
      p.beginPath()
      p.arc(q, y + 42 + (i % 2) * 47, 20 + i * 6, 0, TAU)
      p.fill()
    }
  } else if (index === 2) {
    say('Current situation', 52, 86, 96, white, 750, 1040)
    const scale = 290 / Math.max(1, left, right)
    for (const [i, val] of [left, right].entries()) {
      const x = 61 + 527 * i
      rounded(p, x, 167, 500, 375, 22, '#082f28')
      rounded(p, x + 353, 506 - (val * scale + 9), 102, val * scale + 9, 5, i ? lime : mint)
      say(i ? 'Bronze' : 'Green', x + 40, 235, 56, i ? lime : mint, 600)
      say(String(val), x + 39, 397, 181)
    }
  } else {
    say('Next steps', 57, 97, 123)
    for (let i = 0; i < 3; i++) {
      const x = 54 + 353 * i
      rounded(p, x, 217, 332, 294, 15, i === 2 ? lime : mint)
      say('0' + (i + 1), x + 28, 299, 82, '#017554')
      say(['Align', 'Jump', 'Invoice'][i], x + 28, 417, 81, '#042c28', 810, 280)
    }
  }
  p.fillStyle = '#82dcb5'
  p.fillRect(52, 586, 1048, 2)
  label(
    p,
    index === 2 ? 'Touch count   /   ' + total : 'Bird Consulting Group',
    55,
    613,
    26,
    '#d7fff2',
    'left',
    650
  )
  label(p, 'COURTSIDE STRATEGY     /     0' + (index + 1), 1095, 613, 21, '#c8e5d9', 'right', 500)
}

function screen(root, s, animate) {
  const isDeck = s === -1
  const g = group(root, 12.16 * s, 4.91, -5.52)
  g.rotation.y = -s * 0.945
  animate.push((t, l, fft, game, local, p) => {
    g.scale.setScalar((1 - 0.372 * p) * (game ? 1 : 0.748))
    g.position.set(s * (12.16 - 4.572 * p), -0.54 + 5.45 * g.scale.y + (game ? 0 : 0.893), -5.52 - 5.894 * p)
    g.rotation.y = -s * (0.945 - 0.534 * p)
  })
  const h = 5.12,
    w = isDeck ? 9.35 : 9.37,
    trim = gold(),
    silvered = metal('steel')
  const rig = group(g)
  for (const sign of [-1, 1]) {
    const x = (w * 0.5 - 0.86) * sign
    for (const dx of [-0.24, 0.24])
      for (const z of [-0.69, -1.15])
        tube(rig, silvered, [x + dx, -5.41, z], [x + dx, 2.56, z], 0.078, 0.078, 9)
    for (let j = 0; j < 10; j++) {
      const y = -5.39 + j * 0.78
      tube(rig, trim, [x - 0.24, y, -0.69], [x + 0.24, y + 0.78, -0.69], 0.04)
      tube(rig, silvered, [x + 0.24, y, -0.69], [x - 0.24, y + 0.78, -0.69], 0.04)
      tube(rig, trim, [x + 0.24 * sign, y, -0.7], [x + 0.24 * sign, y + 0.78, -1.15], 0.04)
      tube(rig, silvered, [x - 0.24, y, -0.69], [x + 0.24, y, -0.69], 0.052)
    }
    box(rig, midnight, x, -5.31, -0.855, 1.1, 0.46, 1.39, 0.064)
    box(rig, trim, x, -5.06, -0.855, 1.12, 0.066, 1.4, 0.032)
  }
  box(rig, midnight, 0, 0, -0.43, w + 0.72, h + 0.79, 0.56, 0.14)
  box(rig, trim, 0, 0, -0.146, w + 0.69, h + 0.735, 0.146, 0.067)
  box(rig, 0x46291c, 0, 0, -0.045, w + 0.561, h + 0.587, 0.163, 0.056)
  box(rig, trim, 0, 0, 0.024, w + 0.165, h + 0.178, 0.108, 0.043)
  for (let s of [-1, 1]) {
    for (let k = -9; k <= 9; k++) {
      const x = k * 0.51,
        y = s * (h / 2 + 0.194)
      small(rig, flat(0xfff4ac), x, y, 0.061, 0.055, 0.055, 0.064)
      halo(rig, x, y, 0.136, 0xffad39, 0.27, 0.93)
    }
    for (let k = -5; k <= 5; k++) {
      small(rig, flat(0xffedac), s * (w / 2 + 0.19), k * 0.414, 0.062, 0.056, 0.057, 0.049)
      halo(rig, s * (w / 2 + 0.19), k * 0.414, 0.16, 0xffbd45, 0.27, 0.77)
    }
    for (const d of [-1, 1]) {
      const x = s * (w / 2 + 0.195),
        y = d * (h / 2 + 0.191)
      torus(rig, trim, x, y, 0.097, 0.14, 0.051)
      small(rig, flat(0xffefbf), x, y, 0.112, 0.069)
      halo(rig, x, y, 0.15, 0xffaf47, 0.45, 0.81)
    }
  }
  for (let j = -2; j <= 2; j++) {
    const x = 1.905 * j,
      y = h * 0.5 + 0.75
    pipe(
      rig,
      silvered,
      [
        [x, y - 0.53, -0.4],
        [x, y + 0.06, -0.37],
        [x, y + 0.03, 0.6],
        [x, y - 0.21, 0.99]
      ],
      0.064,
      9
    )
    const d = group(rig, x, y - 0.243, 0.97)
    d.rotation.x = -0.55
    cyl(d, 0x18222a, 0, 0, 0, 0.175, 0.295, 0.28, 9)
    disk(d, flat(0xffe79b), 0, -0.143, 0, 0.26, 0.024, 9)
    halo(d, 0, -0.17, 0.067, 0xffb94a, 0.89, 0.77)
  }
  if (isDeck) {
    const r = rng(649)
    for (const sign of [-1, 1]) {
      for (let k = 0; k < 6; k++) {
        const x = sign * (w * 0.5 + 0.28 - k * 0.147)
        let prev = [x, h / 2 + 0.34, 0.14]
        for (let i = 0; i < 14 - 3.2 * k; i++) {
          const pt = [x + 0.063 * Math.cos(i + k), h / 2 + 0.36 - i * 0.178, 0.171 + 0.1 * r()]
          tube(rig, 0x5d7335, prev, pt, 0.017)
          const l = rock(
            rig,
            [0x4f862d, 0x81bd33, 0x2d6c3a][Math.floor(r() * 3)],
            pt[0] + sign * 0.074 * (i % 2 ? 1 : -1),
            pt[1],
            pt[2],
            0.125,
            0.19,
            0.044,
            1
          )
          l.rotation.z = (i % 2 ? 0.71 : -0.61) * sign
          prev = pt
        }
      }
    }
  }
  seal(rig)
  if (isDeck) {
    const map = canvasTexture(1152, 640, (p) => slide(p, 0, 0, 0, 0))
    face(g, map, 0, 0, 0.088, w, h, 0.037)
    let previous = '0'
    animate.push((t, level, fft, game) => {
      const index = t && game ? Math.floor((game.tick * DT) / 7) % 4 : 0
      const token =
        index === 2 ? [index, ...game.score, game.rallies, game.ball.hits].join('-') : String(index)
      if (previous === token) return
      previous = token
      const hits = game ? game.stats[0].hits + game.stats[1].hits : 0
      slide(map.image.getContext('2d'), index, game?.score[0] || 0, game?.score[1] || 0, hits)
      map.needsUpdate = true
    })
  } else {
    const image = courtArt('bcg')
    const map = new T.Texture(image)
    if (image.complete && image.naturalWidth) map.needsUpdate = true
    else
      image.addEventListener(
        'load',
        () => {
          map.needsUpdate = true
        },
        { once: true }
      )
    map.colorSpace = T.SRGBColorSpace
    map.anisotropy = 6
    map.repeat.set(0.996, 0.49)
    map.offset.set(0.002, 0.51)
    face(g, map, 0, 0, 0.09, w, h, 0.032)
    // Two in-world ads. Only the UV offset changes, no image decoding mid-game.
    animate.push((t, l, fft, game) => {
      map.offset.y = t && game && Math.floor((game.tick * DT) / 11) % 2 ? 0.004 : 0.508
    })
  }
}

function guest(root, i, s) {
  const p = group(root)
  const col = [0xd59460, 0x53596b, 0xfdf5d6, 0x995537, 0xf5b15e, 0xb1a998][i],
    cheek = 0xffe4ba,
    coat = [0x19304b, 0x473346, 0x34475c][i % 3],
    ink = 0x2e1925
  small(p, coat, 0, 0.88, 0, 0.354, 0.44, 0.28)
  box(p, 0xfff2dc, 0, 0.982, 0.253, 0.252, 0.372, 0.078, 0.038)
  box(p, i % 2 ? 0xfbb239 : 0xd8504b, 0, 0.979, 0.318, 0.079, 0.334, 0.05, 0.023)
  small(p, col, 0, 1.526, 0, 0.462, 0.409, 0.41)
  for (const j of [-1, 1]) {
    const bunny = i === 2 || i === 5
    const o = small(
      p,
      col,
      j * 0.277,
      1.832 + (bunny ? 0.214 : 0),
      -0.026,
      0.143,
      bunny ? 0.42 : 0.169,
      0.115
    )
    o.rotation.z = -j * (bunny ? 0.251 : 0.52)
    small(
      p,
      bunny ? 0xffb8bc : 0x784333,
      j * 0.297,
      o.position.y,
      0.058,
      0.077,
      bunny ? 0.278 : 0.09,
      0.041
    ).rotation.z = o.rotation.z
    small(p, cheek, j * 0.132, 1.421, 0.32, 0.209, 0.15, 0.128)
    small(p, ink, j * 0.167, 1.584, 0.389, 0.049, 0.07, 0.035)
    small(p, 0xffffff, j * 0.167 - 0.013, 1.612, 0.421, 0.015)
    if (i % 3 !== 0) torus(p, ink, j * 0.181, 1.59, 0.443, 0.14, 0.021)
    tube(p, coat, [j * 0.195, 0.749, 0.078], [j * 0.25, 0.658, 0.45], 0.143, 0.126)
    small(p, ink, j * 0.247, 0.505, 0.59, 0.142, 0.128, 0.19)
    const y = j === s ? 1.28 : 0.83
    tube(p, coat, [j * 0.239, 1.069, 0], [j * 0.45, y, 0.24], 0.126, 0.092)
    small(p, col, j * 0.45, y, 0.26, 0.099, 0.112, 0.115)
  }
  if (i % 3 !== 0) tube(p, ink, [-0.052, 1.599, 0.443], [0.052, 1.599, 0.443], 0.018)
  small(p, ink, 0, 1.479, 0.439, 0.081, 0.054, 0.039)
  pipe(
    p,
    ink,
    [
      [-0.07, 1.365, 0.423],
      [0, 1.331, 0.428],
      [0.07, 1.365, 0.423]
    ],
    0.015,
    5,
    4
  )
  seal(p)
  return p
}

export function boardroom(still, root, animate) {
  const trim = gold(),
    random = rng(121)
  for (const s of [-1, 1]) {
    screen(root, s, animate)
    for (let k = 0; k <= 8; k++) {
      const x = -16 + k * 4,
        z = s * 14
      box(still, 0x223e47, x, 0, z, 3.99, 1.34, 0.31)
      box(still, trim, x, 0.71, z, 4, 0.076, 0.435)
      for (let j = 0; j < 3; j++) {
        box(still, pine, x + j - 1, 0.153, z, 0.77, 0.28, 0.47)
        box(still, flat(0xffd370), x + j - 1, 0.17, z, 0.59, 0.069, 0.48)
      }
      if (k % 2 === 0) {
        disk(still, trim, x, 1.94, z, 0.072, 2.45, 8)
        disk(still, midnight, x, 0.948, z, 0.132, 0.58, 8)
        small(still, flat(0xffedb8), x, 3.33, z, 0.277, 0.33, 0.277)
        cyl(still, midnight, x, 3.73, z, 0.05, 0.36, 0.25, 8)
        halo(still, x, 3.36, z, 0xffad45, 1.22, 0.7)
      }
    }
    // A velvet rope lounge with pocket watches, coffee and a tiny laptop.
    for (const z of [-10.67, 4.5, 10.37]) {
      const x = s * (z > 0 ? 9.19 : 11.22)
      shade(still, x, -0.574, z, 4.5, 3.7, 0.89)
      box(still, pine, x, 0.087, z, 1.354, 1.381, 1.354, 0.076)
      for (const y of [-0.49, 0.14, 0.738]) box(still, trim, x, y, z, 1.39, 0.065, 1.39, 0.025)
      for (const sign of [-1, 1]) {
        box(still, trim, x + sign * 0.64, 0.08, z, 0.055, 1.147, 1.382)
        box(still, trim, x, 0.08, z + sign * 0.64, 1.379, 1.148, 0.047)
      }
      disk(still, 0x633526, x, 1.19, z, 0.098, 1.32, 8)
      shrub(still, x, 1.84, z, 0.864, 8725 + Math.floor(z * 11), 0x628927)
      for (let n = 0; n < 7; n++) {
        const a = random() * 6.28
        small(still, 0xfff2bd, x + 0.49 * Math.cos(a), 0.797, z + 0.5 * Math.sin(a), 0.121, 0.112, 0.108)
      }
    }
    for (let k = 0; k < 3; k++) {
      const z = -5.55 + k * 3.67
      const x = s * (9.16 + 0.06 * k)
      const chair = group(still, x, 0, z)
      chair.rotation.y = -s * 0.982
      shade(chair, 0, -0.571, 0.02, 3.6, 3.45, 0.88)
      box(chair, emerald, 0, 0.18, -0.17, 1.69, 1.446, 1.556, 0.248)
      box(chair, 0x0c6351, 0, 1.04, -0.715, 1.71, 1.59, 0.463, 0.159)
      box(chair, 0x0c6857, 0, 0.798, 0.18, 1.311, 0.34, 1.029, 0.128)
      for (const sign of [-1, 1]) {
        box(chair, emerald, sign * 0.689, 0.931, -0.064, 0.352, 0.798, 1.358, 0.131)
        box(chair, trim, sign * 0.689, 0.992, 0.627, 0.299, 0.066, 0.04, 0.016)
      }
      const person = guest(root, k + (s === 1 ? 3 : 0), s)
      person.rotation.y = chair.rotation.y
      person.position.set(x, 0.269, z)
      animate.push((t, energy) => {
        person.position.y = 0.269 + Math.sin(t * 2.5 + k) * 0.023 + energy * 0.137
        person.rotation.z = (energy * 0.14 + 0.034) * Math.sin(t * 4.5 + k)
      })
      if (k === 2) continue
      const table = group(still, x, -0.565, z + 1.82)
      shade(table, 0, 0.015, 0, 2.79, 2.81, 0.77)
      disk(table, trim, 0, 0.068, 0, 0.47, 0.108)
      disk(table, trim, 0, 0.671, 0, 0.068, 1.36)
      disk(table, trim, 0, 1.33, 0, 0.68, 0.087)
      disk(table, 0x5d3a23, 0, 1.383, 0, 0.641, 0.032)
      disk(table, trim, 0, 1.451, 0, 0.233, 0.077)
      disk(table, trim, 0, 1.795, 0, 0.036, 0.703)
      cyl(table, flat(0xffc362), 0, 2.13, 0, 0.232, 0.402, 0.435, 18)
      disk(table, flat(0xfff1b0), 0, 1.926, 0, 0.41, 0.05, 18)
      small(table, trim, 0, 2.39, 0, 0.067)
      halo(table, 0, 2.06, 0.06, 0xffb031, 1.39, 0.86)
      disk(table, 0xf4efdf, 0, 1.445, 0.459, 0.19, 0.035)
      disk(table, 0xfaf6ea, 0, 1.515, 0.459, 0.124, 0.177)
      disk(table, 0x4e2418, 0, 1.609, 0.459, 0.099, 0.009)
      torus(table, 0xfaf6ea, 0.12, 1.54, 0.459, 0.069, 0.017, false, 9)
    }
  }
}
