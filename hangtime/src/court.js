import { environment } from './weather.js'
import { T, TAU, mesh, box, cyl, group, matte, canvasTexture, fuse, pipe, tri, V } from './kit.js'
import { W, L, NET, EDGE, floorAt, rng } from './sim.js'

export const courts = [
  {
    id: 'stockholm',
    label: 'Stockholm',
    spot: 'Södermalm · Slussen',
    near: '#24c6bd',
    far: '#ff7564',
    accent: '#ffcc38',
    post: '#00889b',
    base: '#bc8864',
    music: 0,
    water: 1
  },
  {
    id: 'lund',
    label: 'Lund',
    spot: 'LTH · Sjön Sjön',
    near: '#ff872e',
    far: '#9c214b',
    accent: '#fff0b5',
    post: '#a03558',
    base: '#aa6256',
    music: 1,
    water: 1
  },
  {
    id: 'tyreso',
    label: 'Trollbäcken',
    spot: 'Tyresö · Drevviken',
    near: '#408daa',
    far: '#f59543',
    accent: '#ffce59',
    post: '#e14936',
    base: '#996044',
    music: 2,
    water: 1,
    dusk: true
  },
  {
    id: 'ntnu',
    label: 'Gløshaugen',
    spot: 'NTNU · Trondheim',
    near: '#48b1df',
    far: '#9261cb',
    accent: '#82ffcc',
    post: '#3c48a0',
    base: '#ebfaff',
    music: 3,
    night: true
  },
  {
    id: 'bcg',
    label: 'BCG',
    spot: 'Gustav Adolfs torg 18',
    near: '#008365',
    far: '#be7355',
    accent: '#ffca6b',
    post: '#07433b',
    base: '#27353f',
    music: 4,
    night: true
  },
  {
    id: 'harmonic',
    label: 'Harmonic',
    spot: 'Time–frequency plane',
    near: '#284d97',
    far: '#9f3479',
    accent: '#59ffe7',
    post: '#271852',
    base: '#29166b',
    music: 5,
    night: true,
    water: 1
  },
  {
    id: 'varmdo',
    label: 'Värmdö',
    spot: 'Värmdö gymnasium · Gullmarsplan',
    near: '#3084bb',
    far: '#f58045',
    accent: '#ffdf43',
    post: '#235382',
    base: '#aa6952',
    music: 6
  }
]
const isNight = (c) => c.night || c.dusk
function paintFloor(c) {
  return canvasTexture(1536, 2048, (p, w, h) => {
    const r = rng(432)
    const sx = w / (W * 2),
      sz = h / (L * 2)
    const y1 = (h * (EDGE - 0.46)) / (2 * L),
      x1 = (w * (EDGE - 0.46)) / (2 * W)
    for (let i = 0; i < 2; i++) {
      p.fillStyle = i ? c.near : c.far
      p.fillRect(0, (h / 2) * i, w, h / 2)
      const y = i ? h * 0.75 : h * 0.25
      p.save()
      p.translate(w / 2, y)
      p.rotate(i ? 0 : Math.PI)
      p.fillStyle = '#ffffff0e'
      for (let k = -2; k <= 2; k++) {
        p.beginPath()
        const xo = k * w * 0.41
        p.moveTo(xo - 160, -h / 4)
        p.lineTo(xo + 100, -h / 4)
        p.lineTo(xo - 180, h / 4)
        p.lineTo(xo - 440, h / 4)
        p.fill()
      }
      p.restore()
    }
    p.save()
    p.lineWidth = x1 * 1.86
    p.strokeStyle = '#00184423'
    p.strokeRect(0, 0, w, h)
    p.strokeStyle = '#ffffffea'
    p.lineWidth = 11
    p.strokeRect(x1, y1, w - 2 * x1, h - 2 * y1)
    for (const z of [-2.75, 0, 2.75]) p.fillRect(x1, h / 2 + z * sz - 5, w - x1 * 2, 10)
    p.lineWidth = 5
    for (const x of [x1, w - x1]) {
      for (const y of [y1, h - y1]) {
        p.strokeStyle = '#ffffffaa'
        p.beginPath()
        p.arc(x, y, 32, 0, TAU)
        p.stroke()
      }
    }
    p.strokeStyle = '#ffffffc0'
    for (let i = 0; i < 2; i++) {
      p.save()
      p.translate(w / 2, i ? h - y1 * 0.46 : y1 * 0.46)
      if (!i) p.rotate(Math.PI)
      p.font = 'italic 850 46px Rubik, sans-serif'
      p.fillStyle = '#fff7eabe'
      p.textAlign = 'center'
      p.textBaseline = 'middle'
      p.fillText(c.label.toUpperCase(), 0, 0)
      for (const s of [-1, 1])
        for (let j = 0; j < 8; j++) {
          const x = s * (213 + j * 24)
          p.beginPath()
          p.moveTo(x - 10 * s, -16)
          p.lineTo(x, 0)
          p.lineTo(x - 10 * s, 16)
          p.stroke()
        }
      p.restore()
    }
    if (c.id === 'harmonic') {
      p.lineWidth = 2
      p.strokeStyle = '#79e5ff55'
      p.beginPath()
      for (let x = 0; x < w; x += sx * 0.5) {
        p.moveTo(x, 0)
        p.lineTo(x, h)
      }
      for (let y = 0; y < h; y += sz * 0.5) {
        p.moveTo(0, y)
        p.lineTo(w, y)
      }
      p.stroke()
    }
    if (c.id === 'bcg') {
      p.lineWidth = 4
      p.strokeStyle = c.accent
      p.strokeRect(x1 - 19, y1 - 19, w - 2 * x1 + 38, h - 2 * y1 + 38)
      p.strokeRect(x1 - 29, y1 - 29, w - 2 * x1 + 58, h - 2 * y1 + 58)
    }
    if (c.id === 'lund') {
      for (const sign of [1, -1]) {
        p.save()
        p.translate(w / 2, h / 2)
        if (sign < 0) p.rotate(Math.PI)
        p.lineWidth = 6
        p.strokeStyle = '#fff1cf94'
        p.fillStyle = '#fff6ce5e'
        if (sign > 0) {
          p.translate(-347, 569)
          p.lineWidth = 3
          p.strokeStyle = '#fff6bf4b'
          p.beginPath()
          for (let k = -4; k < 5; k++) {
            p.moveTo(k * 39, -141)
            p.lineTo(k * 39, 129)
            if (Math.abs(k) < 4) {
              p.moveTo(-157, k * 41)
              p.lineTo(157, k * 41)
            }
          }
          p.stroke()
          p.lineWidth = 6
          p.strokeStyle = '#fffad9ac'
          p.beginPath()
          p.moveTo(-172, 98)
          p.lineTo(172, 98)
          p.moveTo(-125, 118)
          p.lineTo(-125, -153)
          for (let j = -159; j < 160; j++) {
            const y = 96 - 205 * Math.exp(-((j / 66) ** 2))
            if (j === -159) p.moveTo(j, y)
            else p.lineTo(j, y)
          }
          p.stroke()
          p.translate(694, 0)
          p.strokeStyle = '#fff2c06b'
          p.lineWidth = 9
          for (let j = 0; j < 3; j++) {
            p.beginPath()
            p.ellipse(0, 0, 151, 57, (Math.PI * j) / 3, 0, Math.PI * 2)
            p.stroke()
          }
          p.beginPath()
          p.arc(0, 0, 24, 0, Math.PI * 2)
          p.fill()
        } else {
          for (let j = 0; j < 5; j++) p.fillRect(-469 + 54 * j, 688, 39, -51 - 12 * j * j)
          p.beginPath()
          p.moveTo(-484, 591)
          p.lineTo(-396, 528)
          p.lineTo(-331, 515)
          p.lineTo(-207, 392)
          p.lineTo(-234, 392)
          p.moveTo(-207, 392)
          p.lineTo(-207, 422)
          p.stroke()
          p.beginPath()
          p.arc(350, 560, 140, 0, Math.PI * 2)
          p.stroke()
          p.font = 'bold 184px Georgia,serif'
          p.textAlign = 'center'
          p.fillText('kr', 350, 617)
        }
        p.restore()
      }
    }
    // Rubber grain and gentle darkening near the perimeter.
    p.restore()
    for (const [u, v] of [
      [w / 2, 0],
      [0, h / 2]
    ]) {
      const grad = p.createLinearGradient(0, 0, u * 2, v * 2)
      for (const [t, a] of [
        [0, 0.31],
        [0.06, 0.04],
        [0.13, 0],
        [0.87, 0],
        [0.94, 0.04],
        [1, 0.31]
      ])
        grad.addColorStop(t, 'rgba(0,23,62,' + a + ')')
      p.fillStyle = grad
      p.fillRect(0, 0, w, h)
    }
    const img = p.getImageData(0, 0, w, h)
    for (let k = 0; k < img.data.length; k += 4) {
      const n = (r() - 0.5) * 19
      for (let j = 0; j < 3; j++) img.data[k + j] += n
    }
    p.putImageData(img, 0, 0)
  })
}
function court(root, c) {
  const field = new T.PlaneGeometry(W * 2, L * 2, 80, 100).rotateX(-Math.PI / 2)
  const pos = field.attributes.position
  for (let i = 0; i < pos.count; i++) pos.setY(i, floorAt(pos.getX(i), pos.getZ(i)))
  field.computeVertexNormals()
  mesh(root, field, matte(0xffffff, { map: paintFloor(c), roughness: 0.83 }))
  const frame = group(root)
  box(frame, c.base, 0, -0.47, 0, W * 2 + 1.96, 0.88, L * 2 + 1.96, 0.22)
  const wood = !(c.night || c.id === 'lund')
  for (const s of [-1, 1]) {
    box(frame, c.base, s * (W + 0.47), 0.19, 0, 1, 0.75, 2 * L + 1.6, 0.11)
    box(frame, c.base, 0, 0.19, s * (L + 0.47), 2 * W + 1.8, 0.75, 1, 0.11)
    if (wood) {
      for (let i = -19; i <= 19; i++) {
        box(
          frame,
          i % 3 === 0 ? '#ce946c' : i % 2 === 0 ? '#d9a47d' : '#e6b78e',
          s * (W + 0.49),
          0.576,
          i * 0.465,
          0.93,
          0.05,
          0.453,
          0.013
        )
      }
      for (let i = -14; i <= 14; i++) {
        box(
          frame,
          i % 3 === 0 ? '#ce946c' : i % 2 === 0 ? '#d9a47d' : '#e6b78e',
          i * 0.46,
          0.576,
          s * (L + 0.49),
          0.45,
          0.05,
          0.93,
          0.013
        )
      }
    }
    for (const d of [-1, 1]) {
      box(frame, c.accent, s * (W + 0.055), 0.58, d * (L * 0.5), 0.122, 0.105, L, 0.043)
      box(frame, c.accent, d * W * 0.5, 0.58, s * (L + 0.055), W, 0.105, 0.122, 0.043)
    }
    // Lipped edge, with short high-visibility stripes.
    for (let k = -6; k <= 6; k++)
      box(frame, '#fff7df', k * 1.2, 0.615, s * (L + 0.05), 0.62, 0.055, 0.122, 0.022)
    for (let k = -7; k <= 7; k++)
      box(frame, '#fff7df', s * (W + 0.055), 0.615, k * 1.2, 0.122, 0.055, 0.62, 0.022)
    const pole = W + 0.24
    cyl(frame, 0x3c5461, s * pole, 1.38, 0, 0.116, 0.134, 1.65)
    for (let k = 0; k < 3; k++) {
      const y = 0.83 + k * 0.49
      box(frame, c.post, s * pole, y, 0, 0.46, 0.487, 0.5, 0.093)
      if (k === 2) box(frame, c.accent, s * pole, y + 0.1, 0, 0.466, 0.069, 0.51, 0.031)
    }
    cyl(frame, 0xe2eced, s * pole, 2.084, 0, 0.139, 0.145, 0.071)
    cyl(frame, c.post, s * pole, 0.61, 0, 0.28, 0.34, 0.15)
  }
  fuse(frame, { cast: true })
  const net = group(root)
  for (let j = 0; j < 6; j++) {
    const y = 0.225 + ((NET - 0.225) * j) / 5
    barNet(
      net,
      j === 5 || !j ? 0xfff8df : 0x192040,
      0,
      y,
      0,
      2 * W + 0.42,
      j === 5 ? 0.108 : !j ? 0.06 : 0.023,
      0.036
    )
  }
  for (let i = -20; i <= 20; i++)
    barNet(net, 0x1a2543, (i * (W + 0.08)) / 20, (NET + 0.225) / 2, 0, 0.019, NET - 0.225, 0.025)
  const wire = fuse(net, { cast: true })
  // The small amount of sag and vibration is visual. Net collisions are exact at the posts.
  const attr = wire.geometry.attributes.position,
    orig = attr.array.slice()
  return (b, t) => {
    const pulse = b.net / 0.13
    for (let i = 0; i < attr.count; i++) {
      const x = orig[i * 3],
        amp = 1 - (x / W) ** 2
      attr.setY(i, orig[i * 3 + 1] - 0.045 * amp)
      attr.setZ(i, orig[i * 3 + 2] + amp * pulse * Math.sin(34 * t + x * 0.6) * 0.137)
    }
    attr.needsUpdate = true
  }
}
function barNet(root, ...args) {
  box(root, ...args)
}
function flags(root, c) {
  const rig = group(root),
    pal = [c.near, 0xfff2d2, c.far, c.accent]
  for (const s of [-1, 1])
    for (const side of [false, true]) {
      const length = side ? L + 0.74 : W + 0.74,
        edge = side ? W + 0.74 : L + 0.74
      const n = side ? 6 : 5
      const p = (x, y) => (side ? [s * edge, y, x] : [x, y, s * edge])
      for (let i = 0; i <= n; i++) {
        const a = -length + (2 * length * i) / n,
          b = a + (2 * length) / n
        if (side || (i > 0 && i < n)) {
          cyl(rig, c.id === 'bcg' ? 0xc8a063 : 0x9e7954, ...p(a, 1.01), 0.066, 0.083, 0.9, 10)
          cyl(rig, 0xffedc4, ...p(a, 1.46), 0.091, 0.091, 0.08, 12)
          cyl(rig, 0x283249, ...p(a, 0.655), 0.114, 0.142, 0.12, 12)
        }
        if (i === n) break
        pipe(
          rig,
          c.id === 'harmonic' ? 0xffffff : 0xfff4d2,
          [p(a, 1.395), p((a + b) * 0.5, 1.185), p(b, 1.395)],
          0.018,
          8,
          5
        )
        for (let k = 0; k < 6; k++) {
          let t = (k + 0.5) / 6,
            x = a + (b - a) * t,
            y = 1.395 - 0.21 * Math.sin(t * Math.PI)
          const corner = p(x + 0.042, y - 0.365)
          corner[side ? 0 : 2] += s * 0.106
          tri(
            rig,
            pal[(i + k + (side ? 1 : 2)) % 4],
            p(x - 0.188, y - 0.029 * Math.cos(t * Math.PI) * -1),
            p(x + 0.188, y - 0.029 * Math.cos(t * Math.PI)),
            corner
          )
        }
      }
    }
  fuse(rig)
}
export function createCourt(root, c) {
  const env = group(root)
  const terrain = environment(env, c),
    platform = group(env),
    net = court(platform, c)
  flags(platform, c)
  const sun = new T.DirectionalLight(c.dusk ? 0xffcc94 : c.night ? 0xffdfcd : 0xffecd4, c.night ? 1.6 : 2.04)
  sun.position.set(-6, 12, 4)
  sun.castShadow = true
  Object.assign(sun.shadow.camera, { left: -12, right: 12, bottom: -12, top: 12, near: 0.5, far: 34 })
  sun.shadow.camera.updateProjectionMatrix()
  sun.shadow.mapSize.set(1536, 1536)
  sun.shadow.normalBias = 0.019
  sun.shadow.bias = -0.00024
  sun.shadow.radius = 2.4
  env.add(sun)
  const hemi = new T.HemisphereLight(
    c.night ? 0xb0caff : 0xe5f7ff,
    c.dusk ? 0xffb88d : 0xffedf9,
    c.night ? 1.53 : 1.83
  )
  env.add(hemi)
  const rim = new T.DirectionalLight(isNight(c) ? 0x74dcff : 0xddfbff, 1.27)
  rim.position.set(3, 4, -6)
  env.add(rim)
  return { env, sun, ...terrain, net, platform }
}
