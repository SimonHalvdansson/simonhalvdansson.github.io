import { T, TAU, box, cyl, pipe, flat, mesh, group, oval, canvasTexture } from './kit.js'
import { rng } from './sim.js'
import {
  seal,
  gold,
  silver,
  metal,
  face,
  grad,
  disk,
  small,
  torus,
  rock,
  tube,
  lamp,
  shade,
  petalSpray,
  shrub
} from './detail.js'
const night = 0x292138,
  chocolate = 0x5c281e,
  wood = 0x86462c,
  edge = 0xb9703e,
  light = 0xffefc9
const colors = [0xff6c00, 0x8e1240]
const cloth = ['#ed5908', '#811139']
const room = ['Matematik & fysik', 'Industriell ekonomi']
const letter = ['F', 'I']

function flag(parent, i, animate) {
  const x = i ? 3.41 : -3.41
  const brass = gold()
  disk(parent, brass, x, 3.55, -1.14, 0.065, 7.5, 10)
  small(parent, brass, x, 7.42, -1.14, 0.153)
  disk(parent, night, x, 7.18, -1.14, 0.12, 0.065, 9)
  const map = canvasTexture(384, 256, (p, w, h) => {
    p.fillStyle = cloth[i]
    p.fillRect(0, 0, w, h)
    for (const j of [-1, 1]) {
      p.fillStyle = '#ffdc94'
      p.fillRect(0, j === -1 ? 8 : h - 13, w, 6)
    }
    p.fillStyle = '#fff8dc'
    p.font = 'bold 228px Georgia,serif'
    p.textAlign = 'center'
    p.fillText(letter[i], 194, 201)
  })
  const w = 2.47,
    g = new T.PlaneGeometry(w, 1.574, 22, 4),
    v = g.attributes.position
  const m = mesh(parent, g, flat(0xffffff, { map, side: T.DoubleSide, vertexColors: true }), x, 6.37, -1.14)
  const col = new T.Float32BufferAttribute(new Float32Array(v.count * 3), 3)
  g.setAttribute('color', col)
  animate.push((t) => {
    for (let k = 0; k < v.count; k++) {
      const u = g.attributes.uv.getX(k),
        v0 = g.attributes.uv.getY(k)
      const q = i ? 1 - u : u
      const phase = q * 8 - 3.4 * t + i * 2.27
      const a = Math.sin(phase)
      v.setXYZ(
        k,
        (i ? -q : q) * w,
        (v0 - 0.5) * 1.574 - 0.16 * q + 0.109 * q * a,
        0.041 + Math.sin(phase + v0 * 0.5) * 0.2 * q
      )
      const l = 0.82 + 0.18 * Math.sin(phase - 0.4)
      col.setXYZ(k, l, l, l)
    }
    col.needsUpdate = v.needsUpdate = true
  })
}

// The two supporters are constructed from separate sweater, face, muzzle,
// antler and paw pieces. Their rigs move independently of the two players.
function supporter(parent, i, animate) {
  const g = group(parent, i ? 0.59 : -0.37, 1.49, 0.13),
    fur = i ? 0xfff7eb : 0xbe6833,
    shade = i ? 0xe0d2bd : 0x8a4922
  const body = group(g),
    faceRig = group(g, 0, 2.35, 0.03),
    fist = group(g, i ? -1.025 : 1.04, 1.205, 0.15)
  const top = colors[i]
  oval(body, top, 0, 0.7, 0, 1.113, 1.178, 0.821, 22)
  cyl(body, top, 0, 1.109, 0, 0.827, 1.039, 0.597, 25).scale.z = 0.76
  torus(body, i ? 0x6b0e31 : 0xdf4c0b, 0, 1.468, 0, 0.764, 0.131, true).scale.z = 0.807
  torus(body, light, 0, 1.527, 0, 0.73, 0.068, true).scale.z = 0.79
  const patch = canvasTexture(192, 192, (p) => {
    p.fillStyle = '#fff8dc'
    p.font = 'bold 178px Georgia,serif'
    p.textAlign = 'center'
    p.shadowColor = '#41201788'
    p.shadowBlur = 5
    p.fillText(letter[i], 96, 156)
  })
  face(body, patch, 0, 0.821, 0.828, 0.933, 0.933, 0, { transparent: true, alphaTest: 0.21 })
  const side = i ? 1 : -1
  tube(body, top, [0.786 * side, 1.25, 0], [1.295 * side, 0.734, 0.168], 0.372, 0.282, 14)
  small(body, top, 1.304 * side, 0.697, 0.171, 0.302, 0.293, 0.292)
  tube(body, top, [1.312 * side, 0.703, 0.19], [1.202 * side, 0.63, 0.927], 0.294, 0.252, 14)
  small(body, light, 1.21 * side, 0.636, 0.89, 0.267, 0.226, 0.19)
  oval(body, fur, 1.18 * side, 0.513, 1.18, 0.353, 0.285, 0.386, 16)
  for (let j = -1; j <= 1; j++) small(body, fur, 1.19 * side + j * 0.171, 0.451, 1.41, 0.129, 0.181, 0.142)
  tube(fist, top, [0, 0, 0], [-0.51 * side, 0.702, 0.266], 0.36, 0.266, 14)
  oval(fist, top, -0.52 * side, 0.704, 0.269, 0.286, 0.293, 0.271, 14)
  tube(fist, top, [-0.529 * side, 0.718, 0.264], [-0.486 * side, 1.141, 0.385], 0.28, 0.25, 13)
  cyl(fist, light, -0.501 * side, 1.11, 0.365, 0.278, 0.274, 0.108, 16)
  const hand = group(fist, -0.472 * side, 1.428, 0.468)
  oval(hand, fur, 0, 0, 0, 0.385, 0.423, 0.364, 17)
  for (let a = -1; a <= 1; a++) small(hand, fur, a * 0.211, 0.186, 0.191, 0.157, 0.217, 0.171)
  small(hand, fur, 0.275 * side, i ? -0.061 : 0.319, 0.24, 0.18, i ? 0.206 : 0.337, 0.177).rotation.z =
    -side * 0.26
  oval(faceRig, fur, 0, 0.018, 0, 1.022, 1, 0.89, 25)
  oval(faceRig, fur, 0, -0.128, 0.08, 1.026, 0.829, 0.859)
  for (let s of [-1, 1]) {
    if (i) {
      small(faceRig, fur, 0.806 * s, 0.659, -0.047, 0.272, 0.277, 0.226)
      small(faceRig, 0xb69894, 0.834 * s, 0.688, 0.081, 0.151, 0.16, 0.111)
    } else {
      const ear = oval(faceRig, fur, s * 0.961, 0.413, -0.035, 0.492, 0.214, 0.219, 15)
      ear.rotation.z = s * 0.29
      oval(faceRig, 0x743624, s * 1.026, 0.41, 0.071, 0.357, 0.136, 0.161, 12).rotation.z = s * 0.29
      const antler = group(faceRig, s * 0.542, 0.577, -0.165),
        cream = 0xffcc80
      pipe(
        antler,
        cream,
        [
          [0, 0, 0],
          [s * 0.422, 0.337, 0],
          [s * 0.918, 0.473, -0.055],
          [s * 1.133, 0.804, -0.145],
          [s * 1.126, 1.062, -0.127]
        ],
        0.178,
        15,
        9
      )
      for (let j = 0; j < 3; j++) {
        const x = s * (0.336 + j * 0.355)
        const y = 0.226 + j * 0.156
        const q = [x + s * (0.034 + j * 0.071), y + 0.542 - j * 0.081, -0.11]
        tube(antler, cream, [x, y, -0.058], q, 0.181, 0.133, 10)
        small(antler, cream, ...q, 0.133)
      }
      small(antler, cream, s * 1.126, 1.062, -0.127, 0.178)
    }
    oval(faceRig, 0xfff7e7, s * 0.374, 0.205, 0.764, 0.204, 0.262, 0.134)
    oval(faceRig, night, s * 0.331, 0.211, 0.873, 0.12, 0.171, 0.074, 16)
    small(faceRig, 0xffffff, s * 0.331 - 0.021, 0.27, 0.934, 0.041)
    pipe(
      faceRig,
      i ? 0x674f54 : chocolate,
      [
        [s * 0.198, 0.51, 0.698],
        [s * 0.363, 0.584, 0.627],
        [s * 0.527, 0.534, 0.56]
      ],
      0.051,
      10,
      6
    )
  }
  oval(faceRig, 0x4e1722, 0, -0.456, 0.811, 0.421, 0.309, 0.139)
  oval(faceRig, 0xff7373, 0.035, -0.578, 0.923, 0.272, 0.126, 0.059)
  if (i) {
    for (const s of [-1, 1]) oval(faceRig, 0xfffced, s * 0.177, -0.161, 0.826, 0.327, 0.237, 0.206, 15)
    oval(faceRig, night, 0, -0.041, 1.026, 0.214, 0.131, 0.097)
    small(faceRig, 0x8e787c, -0.073, 0.005, 1.106, 0.049, 0.027, 0.017)
  } else {
    oval(faceRig, 0xe49c5e, 0, -0.122, 0.845, 0.791, 0.463, 0.496, 22)
    for (let s of [-1, 1]) {
      oval(faceRig, 0x693220, s * 0.329, -0.084, 1.294, 0.073, 0.115, 0.042, 14).rotation.z = s * 0.242
      oval(faceRig, 0x7d391e, s * 0.143, 0.965, 0.074, 0.13, 0.242, 0.162, 12).rotation.z = s * 0.497
    }
    oval(faceRig, 0x71351c, 0, 0.984, 0.142, 0.144, 0.276, 0.162, 12).rotation.z = -0.453
  }
  seal(body)
  seal(fist)
  seal(faceRig)
  animate.push((t, power) => {
    const a = 3 * t + i * 2.7
    faceRig.rotation.set(
      0.031 * Math.cos(a) - 0.11,
      0.056 * Math.cos(a * 0.6) + side * 0.109,
      side * 0.079 + 0.05 * Math.sin(a)
    )
    fist.rotation.z = side * (0.08 + 0.109 * Math.sin(a) - 0.32 * power)
    fist.rotation.x = 0.055 * Math.sin(a) + 0.18
    g.position.y = 1.49 + 0.046 * Math.cos(a) + 0.129 * power
  })
}
function chalk(g, i) {
  const p = group(g, i ? 1.132 : -1.12, 3.431, -1.344)
  for (let s of [-1, 1]) box(p, chocolate, 2.32 * s, -1.023, -0.12, 0.198, 4.88, 0.149)
  box(p, edge, 0, 0, -0.11, 5.42, 3.34, 0.188, 0.066)
  box(p, 0xe4b371, 0, 0, -0.015, 5.21, 3.13, 0.077, 0.025)
  const map = canvasTexture(800, 464, (ctx, w, h) => {
    const rand = rng(2370)
    ctx.fillStyle = grad(ctx, 0, 0, 0, h, ...(i ? ['#40283a', '#242035'] : ['#20483e', '#193537']))
    ctx.fillRect(0, 0, w, h)
    ctx.fillStyle = '#ffffff22'
    for (let k = 0; k < 8000; k++) ctx.fillRect(w * rand(), h * rand(), rand() * 4, rand() * 1.738)
    ctx.translate(i ? 408 : 28, 23)
    ctx.save()
    ctx.strokeStyle = '#fff7f01d'
    ctx.lineWidth = 2
    ctx.beginPath()
    for (let k = 1; k < 8; k++) {
      ctx.moveTo(0, k * 52)
      ctx.lineTo(377, k * 52)
      ctx.moveTo(k * 52, 1)
      ctx.lineTo(k * 52, 421)
    }
    ctx.stroke()
    ctx.fillStyle = '#fff7e1'
    ctx.font = 'italic 65px Georgia,serif'
    ctx.fillText(i ? 'ROI ↑' : 'E = mc²', 20, 68)
    if (i) {
      ctx.fillStyle = '#ffbf54'
      for (let j = 0; j < 6; j++) ctx.fillRect(24 + j * 57, 389, 39, -42 - j ** 1.7 * 11)
      ctx.beginPath()
      ctx.strokeStyle = '#fefac0'
      ctx.lineWidth = 8
      ctx.moveTo(16, 322)
      ctx.lineTo(133, 263)
      ctx.lineTo(207, 239)
      ctx.lineTo(342, 107)
      ctx.lineTo(310, 107)
      ctx.moveTo(342, 107)
      ctx.lineTo(342, 139)
      ctx.stroke()
    } else {
      ctx.strokeStyle = '#fff8e2'
      ctx.lineWidth = 4
      ctx.beginPath()
      ctx.moveTo(16, 252)
      ctx.lineTo(359, 252)
      ctx.moveTo(178, 109)
      ctx.lineTo(178, 381)
      ctx.stroke()
      ctx.strokeStyle = '#ffe587'
      ctx.lineWidth = 7
      ctx.beginPath()
      for (let j = 0; j < 348; j++)
        ctx.lineTo(j, 248 - 83 * Math.sin((j - 179) * 0.039) * Math.exp(-(((j - 178) * 0.007) ** 2)))
      ctx.stroke()
      ctx.font = 'italic 46px Georgia,serif'
      ctx.fillStyle = '#edffee'
      ctx.fillText('∫ f(x) dx', 99, 399)
    }
    ctx.restore()
  })
  face(p, map, 0, 0, 0.036, 5.05, 2.958)
  box(p, wood, 0, -1.565, 0.087, 5.52, 0.158, 0.448)
  box(p, light, i ? 1.875 : -1.84, -1.421, 0.16, 0.375, 0.093, 0.116)
}
function banner(parent, i) {
  const g = group(parent, 0, 1.09, 1.275)
  box(g, wood, 0, 0, -0.161, 7.78, 1.487, 0.229, 0.031)
  box(g, colors[i], 0, 0, -0.032, 7.462, 1.49, 0.119, 0.04)
  const map = canvasTexture(1200, 240, (p, w, h) => {
    p.fillStyle = grad(
      p,
      0,
      0,
      w,
      h,
      ...(i ? ['#671132', '#b42452', '#811339'] : ['#d44a04', '#f37500', '#cb3e02'])
    )
    p.fillRect(0, 0, w, h)
    for (let k = 0; k < w; k += 83) {
      p.fillStyle = grad(p, k, 0, k + 81, 0, '#1402001e', '#fffcca19', '#1402001e')
      p.fillRect(k, 0, 82, h)
    }
    p.fillStyle = '#ffdc94'
    p.fillRect(0, 8, w, 4)
    p.fillRect(0, h - 12, w, 4)
    for (let s of [-1, 1])
      for (let k = 0; k < 8; k++) {
        p.save()
        const y = k * 22 + 46,
          x = (s === 1 ? w - 97 : 97) + s * 46 * Math.sin(k * 0.36)
        p.translate(x, y)
        p.rotate(s * (1.09 - 0.1 * k))
        p.beginPath()
        p.ellipse(0, 0, 18, 6, 0, 0, TAU)
        p.fill()
        p.restore()
      }
    p.textAlign = 'center'
    p.textBaseline = 'middle'
    p.shadowColor = '#34051a8a'
    p.shadowOffsetY = 6
    p.fillStyle = '#fff5ce'
    p.font = 'italic bold 137px Georgia,serif'
    p.fillText(room[i], w / 2, h / 2 + 1, 920)
  })
  face(g, map, 0, 0, 0.031, 7.391, 1.486, 0.031)
  for (let j = -29; j <= 29; j++) box(g, 0xffbb50, j * 0.123, -0.778, 0, 0.055, 0.125, 0.094)
}
function science(g, spin, animate) {
  const brass = gold(),
    iron = metal('steel'),
    glass = silver()
  const o = group(g, -2.892, 1.875, 0.386)
  for (let k = 0; k < 3; k++) {
    tube(o, brass, [0, 0, 0], [0, 0.861, 0], 0.068)
    disk(o, brass, 0, 0.11, 0, 0.281, 0.164)
    const hoop = torus(spin, brass, -2.89, 3.299, 0.43, 0.823, 0.032, false, 32)
    hoop.scale.y = 0.392
    hoop.rotation.z = (k * TAU) / 3
    small(
      o,
      flat(0x8bffff),
      0.818 * Math.cos((k * TAU) / 3),
      1.424 + 0.818 * Math.sin((k * TAU) / 3),
      0.039,
      0.085
    )
  }
  small(o, flat(0x7cfdff), 0, 1.424, 0.04, 0.14)
  const r = group(spin, 2.347, 1.919, -0.049)
  for (let s of [-1, 1]) {
    tube(r, brass, [s * 0.534, 0, 0.179], [0, 1.088, 0], 0.061)
    tube(r, iron, [0, 0, -0.465], [0, 1.075, 0], 0.042)
  }
  const q = group(r, 0, 1.055, 0)
  q.rotation.z = -0.947
  cyl(q, brass, 0, 0, 0, 0.218, 0.112, 1.819, 14)
  for (let j = -1; j <= 2; j++) disk(q, iron, 0, j * 0.451, 0, 0.179 + 0.028 * j, 0.101, 18)
  disk(q, glass, 0, 0.977, 0, 0.229, 0.066)
  for (let k = 0; k < 3; k++) {
    const x = -1.848 + k * 0.397
    const h = [0.247, 0.299, 0.193][k]
    cyl(g, glass, x, 2.114, 1.013, 0.078, 0.222, 0.412, 12)
    cyl(g, flat([0xff9636, 0x23d5da, 0xff6382][k]), x, 1.953 + h / 2, 1.013, 0.151, 0.224, h, 11)
    disk(g, glass, x, 2.4, 1.013, 0.082, 0.207, 10)
    disk(g, brass, x, 2.514, 1.013, 0.101, 0.043, 10)
  }
  const scope = group(g, 1.006, 2.236, 0.973)
  box(scope, iron, 0, 0, -0.216, 1.63, 0.775, 0.528, 0.093)
  const tex = canvasTexture(256, 106, (p, w, h) => {
    p.fillStyle = '#042c2f'
    p.fillRect(0, 0, w, h)
    p.lineWidth = 2
    p.strokeStyle = '#095659'
    p.beginPath()
    for (let i = 0; i < 12; i++) {
      p.moveTo(0, 22 * i)
      p.lineTo(w, 22 * i)
      p.moveTo(22 * i, 0)
      p.lineTo(22 * i, h)
    }
    p.stroke()
    p.beginPath()
    p.strokeStyle = '#22ffec'
    p.lineWidth = 5
    for (let i = 0; i < w; i++) p.lineTo(i, h / 2 + 33 * Math.sin(i * 0.13) * Math.cos(i * 0.045))
    p.stroke()
  })
  face(scope, tex, -0.115, 0, 0.056, 1.208, 0.604, 0.07)
  for (let k = 0; k < 2; k++) small(scope, brass, 0.624, k * 0.284 - 0.142, 0.073, 0.086)
  seal(spin)
  animate.push((t) => {
    spin.position.y = 0.01 * Math.cos(t)
  })
}
function treasury(g) {
  const brass = gold(),
    copper = metal('copper')
  const rand = rng(154)
  for (let j = 0; j < 12; j++) {
    const s = j < 7 ? -1 : 1
    const x = (1.932 + rand() * 1.397) * s,
      z = rand() * 1.111 - 0.017
    const coins = 2 + Math.floor(rand() * 10)
    for (let k = 0; k < coins; k++) {
      const m = disk(
        g,
        s === 1 && j % 3 === 0 ? copper : brass,
        x + rand() * 0.046,
        1.988 + 0.114 * k,
        z,
        0.284,
        0.103,
        14
      )
      if (k === coins - 1) torus(g, brass, m.position.x, m.position.y + 0.047, z, 0.224, 0.015, true, 12)
    }
  }
  box(g, chocolate, 0.451, 2.276, 0.935, 1.343, 0.791, 0.394, 0.097)
  box(g, wood, 0.451, 2.349, 1.152, 1.289, 0.541, 0.044, 0.022)
  box(g, brass, 0.451, 2.223, 1.201, 0.221, 0.148, 0.089, 0.026)
  pipe(
    g,
    chocolate,
    [
      [0.238, 2.597, 0.94],
      [0.268, 2.823, 0.94],
      [0.645, 2.823, 0.94],
      [0.69, 2.597, 0.94]
    ],
    0.051,
    8
  )
  for (let s of [-1, 1]) box(g, brass, 0.451 + s * 0.454, 2.272, 1.197, 0.059, 0.716, 0.057)
  for (let j = 0; j < 4; j++) {
    const book = group(g, -0.922, 1.977 + j * 0.18, 0.979)
    book.rotation.y = Math.sin(j * 1.713) * 0.394
    box(book, [0x722045, 0x173943, 0x654d25, 0x7e173b][j], 0, 0, 0, 1.188, 0.165, 0.692)
    box(book, light, 0, 0, 0.036, 1.123, 0.109, 0.645)
  }
}
export function faculty(still, root, animate) {
  for (const i of [0, 1]) {
    const s = i ? 1 : -1
    const fixed = group(root, s * 11.532, 0.028, -5.358),
      moving = group(root, ...fixed.position.toArray())
    fixed.rotation.y = moving.rotation.y = -s * 0.915
    const random = rng(496 + i)
    for (let k = -9; k <= 9; k++) {
      const x = 0.475 * k
      box(fixed, [0xc58a58, 0xb47746, 0xd79759][(k + 9) % 3], x, 0, 0, 0.458, 0.328, 5.532, 0.029)
      for (const z of [-2.436, 2.436]) disk(fixed, night, x, 0.167, z, 0.03, 0.014, 6)
    }
    for (let z of [-2.531, 2.531]) {
      box(fixed, chocolate, 0, -0.241, z, 8.946, 0.304, 0.212)
      for (let k = -2; k <= 2; k++) {
        const x = k * 2.025
        disk(fixed, wood, x, -0.337, z, 0.182, 1.447, 9)
        for (let y = 0; y < 4; y++) disk(fixed, 0xf1c880, x, 0.104 + y * 0.058, z, 0.209, 0.038, 10)
        if (Math.abs(k) === 2) lamp(fixed, x, 0.401, z, 0.74)
      }
    }
    shade(fixed, 0, 0.172, 0, 13, 8, 0.81)
    for (let k = -3; k <= 3; k++) box(fixed, wood, k * 1.164, 0.926, 0.05, 0.161, 1.58, 1.84)
    box(fixed, edge, 0, 1.785, 0.137, 7.941, 0.203, 2.508, 0.052)
    box(fixed, 0xe1b57c, 0, 1.885, 0.137, 7.983, 0.054, 2.554, 0.012)
    flag(moving, i, animate)
    supporter(moving, i, animate)
    chalk(fixed, i)
    banner(fixed, i)
    if (!i) science(fixed, group(moving), animate)
    else treasury(fixed)
    for (const d of [-1, 1]) {
      const a = d * 3.971
      shrub(fixed, a, 0.627, 1.474, 0.692, 137 + i + 11 * d)
      for (let j = 0; j < 18; j++) {
        const x = a + (random() - 0.5) * 1.05,
          z = 1.68 + random() * 0.55,
          y = 0.34 + random() * 0.56
        const c = j % 3 ? 0xfffeeb : 0xffb539
        for (let k = 0; k < 5; k++)
          rock(
            fixed,
            c,
            x + Math.cos(k * 1.257) * 0.084,
            y + Math.sin(k * 1.257) * 0.091,
            z,
            0.086,
            0.087,
            0.029
          )
        small(fixed, 0xffa20c, x, y, z + 0.036, 0.058)
      }
    }
    petalSpray(fixed, 0, 0.189, 1.772, 4.11, 751 + i, 0xffa1ac, 91)
    seal(fixed)
    animate.push((t, l, fft, game, local, p) => {
      for (const g of [fixed, moving]) {
        g.position.set(s * (11.532 - 3.87 * p), 0.028 - 0.204 * p, -5.358 - 5.663 * p)
        g.rotation.y = -s * (0.915 - 0.438 * p)
        g.scale.setScalar(1 - 0.357 * p)
      }
    })
  }
}
