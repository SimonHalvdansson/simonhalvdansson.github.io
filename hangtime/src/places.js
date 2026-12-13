import { synthCity } from './frequency.js'
import { drevviken } from './lake.js'
import { school } from './school.js'
import { broadleaf } from './gardens.js'
import { winter } from './winter.js'
import { fir } from './gardens.js'
import { torg } from './torg.js'
import { slussen } from './slussen.js'
import { cumulus } from './skies.js'
import { campus } from './campus.js'
import { forum } from './harmonic.js'
import { faculty } from './lund.js'
import { boardroom } from './boardroom.js'
import { seal } from './detail.js'
import { spectrogram } from './spectrum.js'
import { ground } from './ground.js'
import { T, TAU, mesh, group, box, oval, bar, cyl, flat, fuse, tri, canvasTexture } from './kit.js'
import { rng } from './sim.js'

import { shipping } from './boats.js'
function booth(root, x, z) {
  const g = group(root, x, -0.72, z)
  oval(g, 0x69ae43, 0, 0.08, 0, 2.37, 0.54, 1.92, 16)
  const b = group(g, 0, 0.56, 0)
  b.rotation.y = -0.41
  const frame = 0xff3049,
    shade = 0x193446
  box(b, shade, 0, 1.36, 0, 1.27, 2.64, 1.22)
  for (let j = 0; j < 4; j++) {
    const side = group(b)
    side.rotation.y = Math.PI * 0.5 * j
    box(side, frame, 0, 0.42, 0.64, 1.4, 0.68, 0.106)
    for (let i = -2; i <= 2; i++) box(side, frame, i * 0.318, 1.45, 0.647, 0.076, 2.76, 0.09)
    for (let k = 0; k < 6; k++) box(side, frame, 0, 0.8 + k * 0.34, 0.647, 1.4, 0.048, 0.09)
    for (let k = 0; k < 4; k++)
      box(
        side,
        [0x00e5c3, 0x944dfd, 0xffca25, 0x235fff][k],
        -0.52 + k * 0.32,
        0.56,
        0.719,
        0.324,
        0.31,
        0.06
      ).rotation.z = 0.41
    box(side, 0xfff7b0, 0, 2.677, 0.66, 1.21, 0.26, 0.09)
  }
  box(b, frame, 0, 2.92, 0, 1.55, 0.29, 1.55, 0.09)
  oval(b, frame, 0, 3.01, 0, 0.782, 0.226, 0.75, 16)
}
function bike(root, x, y, z, c) {
  const g = group(root, x, y, z)
  for (const s of [-1, 1]) {
    mesh(g, new T.TorusGeometry(0.405, 0.045, 6, 24), 0x1f2745, s * 0.685, 0.445, 0)
    for (let i = 0; i < 5; i++) {
      let a = (i * TAU) / 5
      bar(
        g,
        0xe7e6ec,
        [s * 0.685, 0.445, 0],
        [s * 0.685 + 0.4 * Math.cos(a), 0.445 + 0.4 * Math.sin(a), 0],
        0.012,
        0.012,
        4
      )
    }
    bar(g, c, [s * 0.685, 0.445, 0], [s * 0.25, 1, 0], 0.042)
  }
  bar(g, c, [-0.685, 0.445, 0], [0, 0.4, 0], 0.044)
  bar(g, c, [0, 0.4, 0], [0.38, 1, 0], 0.044)
  bar(g, c, [-0.25, 1, 0], [0.38, 1, 0], 0.041)
  bar(g, c, [0, 0.4, 0], [-0.32, 1.15, 0], 0.035)
  box(g, 0x1f2745, -0.32, 1.15, 0, 0.37, 0.108, 0.2, 0.048)
  bar(g, 0xe7e6ec, [0.68, 0.45, 0], [0.195, 1.29, 0], 0.036)
  box(g, 0x1f2745, 0.2, 1.28, 0, 0.075, 0.064, 0.68)
}
function lamps(root, x, z) {
  cyl(root, 0x302738, x, 1.73, z, 0.061, 0.115, 4.69)
  cyl(root, 0xc48a31, x, 3.77, z, 0.235, 0.096, 0.26)
  oval(root, 0xffde8b, x, 4.024, z, 0.263, 0.37, 0.263, 12)
  cyl(root, 0x00384a, x, 4.43, z, 0.045, 0.36, 0.29, 8)
  oval(root, 0xc48a31, x, 4.66, z, 0.074)
}
function hoop(root, s) {
  const h = group(root, s * 10.82, -0.47, -13.721)
  h.rotation.y = -s * 0.52
  bar(h, 0x214469, [0, 0, 0], [0, 3.77, 0], 0.089)
  box(h, 0xececea, 0, 3.76, 0.18, 2.43, 1.44, 0.122, 0.044)
  for (const k of [-1, 1]) {
    box(h, 0xf05426, k * 0.438, 3.56, 0.252, 0.065, 0.611, 0.034)
    box(h, 0xf05426, 0, 3.56 + k * 0.31, 0.252, 0.92, 0.065, 0.034)
  }
  const hoop = mesh(h, new T.TorusGeometry(0.447, 0.042, 7, 24), 0xff5709, 0, 3.22, 0.66)
  hoop.rotation.x = Math.PI / 2
  for (let k = 0; k < 14; k++) {
    const a = (k * TAU) / 14
    bar(
      h,
      0xffffff,
      [0.45 * Math.cos(a), 3.22, 0.66 + 0.45 * Math.sin(a)],
      [0.27 * Math.cos(a + 0.34), 2.63, 0.66 + 0.27 * Math.sin(a + 0.34)],
      0.013,
      0.013,
      4
    )
  }
}
function reactive(root) {
  const n = 70,
    m = new T.InstancedMesh(new T.BoxGeometry(0.288, 1, 0.22), flat(0xffffff), n * 2)
  const dummy = new T.Object3D()
  const color = new T.Color()
  for (let i = 0; i < n * 2; i++) m.setColorAt(i, color.setHSL(0.48 + (0.41 * (i % n)) / n, 0.89, 0.62))
  m.frustumCulled = false
  root.add(m)
  return (t, level, fft) => {
    for (let i = 0; i < n * 2; i++) {
      const k = i % n
      const mag = fft?.[Math.floor(k * 1.37)] || 0
      const y =
        0.5 +
        1.2 * (0.5 + 0.5 * Math.sin(k * 0.22 + t * 2)) +
        level * (0.8 + 0.8 * Math.cos(k * 0.57 - t * 6)) +
        mag / 120
      dummy.position.set((k - 34.5) * 0.318, y * 0.5 - 0.46, i < n ? -12.7 : 12.7)
      dummy.scale.y = y
      dummy.updateMatrix()
      m.setMatrixAt(i, dummy.matrix)
    }
    m.instanceMatrix.needsUpdate = true
  }
}
// Locally animated scenery. The same court bounds are used on all seven maps.
export function buildPlace(root, c, world) {
  const still = group(root),
    animate = [],
    r = rng(783),
    trees = []
  switch (c.id) {
    case 'stockholm': {
      slussen(world, root, animate)
      shipping(world, root, animate, c.id)
      break
    }
    case 'tyreso': {
      drevviken(world, root, animate)
      shipping(world, root, animate, c.id)
      break
    }
    case 'lund': {
      campus(world, root, animate)
      faculty(still, root, animate)
      booth(still, 5.15, -14)
      break
    }
    case 'ntnu': {
      winter(world, root, animate)
      for (const s of [-1, 1]) {
        for (let k = 0; k < 15; k++) {
          const x = s * (11.33 + r() * 10.2),
            z = k * 2.53 - 16.365
          const scale = 0.61 + r() * 0.94
          if (Math.hypot(Math.abs(x) - 20.193, z + 11.61) < 4.1 + scale) continue
          if (trees.some(([u, v, s]) => Math.hypot(x - u, z - v) < 1.56 * (s + scale))) continue
          fir(world, x, -0.412, z, scale, true, k % 3 === 0 || Math.abs(x) < 15 ? 2 : 1)
          trees.push([x, z, scale])
          oval(still, 0xe0eaff, x, -0.59, z, 1.94 * scale, 0.46, 1.67 * scale, 20)
        }
        for (let k = 0; k < 5; k++) lamps(still, s * 10.15, k * 5.8 - 12)
      }
      break
    }
    case 'varmdo': {
      school(world, root, animate)
      for (let s of [-1, 1]) {
        hoop(still, s)
        for (let i = 0; i < 6; i++) {
          const x = s * (12.97 + r() * 0.91),
            z = -14.537 + i * 5.653,
            scale = 0.845 + r() * 0.244
          broadleaf(world, x, -0.58, z, scale, i % 2 ? 'maple' : 'amber', i < 4 ? 2 : 1)
          trees.push([x, z, scale])
        }
        for (let j = 0; j < 3; j++) {
          box(still, 0x984926, 7 * s, 0.02, -13 + j * 0.244, 4, 0.11, 0.234)
          box(still, 0xaa5828, 7 * s, 0.42 + j * 0.24, -13, 4, 0.213, 0.09)
        }
        for (let j of [-1, 1]) box(still, 0x2c3e41, 7 * s + j * 1.61, -0.27, -12.75, 0.089, 0.67, 0.57)
        bike(still, 4 * s, -0.57, -12.55, 0x1475d6)
      }
      break
    }
    case 'bcg': {
      torg(world, root, animate)
      boardroom(still, root, animate)
      break
    }
    case 'harmonic': {
      synthCity(world, root, animate)
      animate.push(reactive(root), spectrogram(root))
      forum(still, root, animate)
      break
    }
  }
  cumulus(world, root, c, animate)
  ground(root, c, trees)
  seal(still)
  const snowy = c.id === 'ntnu',
    spark = c.id === 'harmonic' || c.id === 'bcg'
  const count = snowy ? 350 : spark ? 145 : 72
  const flakes = []
  if (['lund', 'varmdo', 'ntnu', 'harmonic', 'bcg'].includes(c.id)) {
    const g = new T.BufferGeometry(),
      p = new Float32Array(count * 3)
    g.setAttribute('position', new T.BufferAttribute(p, 3))
    const style = new T.PointsMaterial({
      size: snowy ? 0.09 : spark ? 0.062 : 0.117,
      transparent: true,
      opacity: 0.91,
      depthWrite: false,
      color: snowy ? 0xffffff : spark ? 0xffdc93 : c.id === 'lund' ? 0xffbbd6 : 0xffac36,
      map: canvasTexture(32, 32, (ctx) => {
        ctx.fillStyle = '#fff'
        ctx.beginPath()
        ctx.ellipse(16, 16, 13, snowy || spark ? 13 : 7, -0.43, 0, TAU)
        ctx.fill()
      })
    })
    const parts = new T.Points(g, style)
    parts.frustumCulled = false
    root.add(parts)
    for (let i = 0; i < count; i++) flakes.push([(r() - 0.5) * 41, r() * 13, (r() - 0.5) * 39, r()])
    animate.push((t) => {
      flakes.forEach(([x, y, z, k], i) => {
        p[3 * i] = x + Math.sin(t + k * 43) * 1.44
        p[3 * i + 1] = ((((y + t * (0.64 + 0.56 * k) * (spark ? 1 : -1)) % 13) + 13) % 13) - 0.65
        p[3 * i + 2] = z
      })
      g.attributes.position.needsUpdate = true
    })
  } else {
    for (let i = 0; i < 6; i++) {
      const bird = group(root)
      for (let s of [-1, 1]) tri(bird, 0xfff7de, [0, 0, 0.05], [0.45 * s, 0.19, -0.21], [0, 0, -0.22])
      fuse(bird)
      animate.push((t) => {
        bird.position.set(
          17 * Math.sin(t * 0.127 + i * 0.24),
          4.54 + Math.sin(t * 0.78 + i) + i * 0.65,
          -18 - i * 0.65
        )
        bird.rotation.z = 0.22 * Math.cos(t * 1.21 + i)
        bird.scale.y = 0.9 * Math.sin(t * 4 + i)
      })
    }
  }
  return (t, level, fft, game, local, portrait) => {
    for (const f of animate) f(t, level, fft, game, local, portrait)
  }
}
