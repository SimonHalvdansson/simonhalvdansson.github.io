import { T, TAU, group, mesh, oval, cyl, bar, box, matte, flat, canvasTexture, blob, fuse, V } from './kit.js'
import { BR, floorAt, clamp, rng } from './sim.js'
import { characterHead } from './face.js'
import { onCourt } from './plush.js'
import { tail as makeTail, backpack } from './back.js'
import { skin as design, asHex } from './roster.js'

const cream = 0xfff4dc,
  ink = 0x16152a
// Eighteen padded strips bend around an inflated cube. The seams are
// modeled, as are the folded edges where three welts meet. Texture space
// follows each strip, so every row of stitches turns with its panel.
let leather
function skin() {
  const rand = rng(220)
  const t = canvasTexture(192, 576, (p, w, h) => {
    p.fillStyle = '#fdfdfd'
    p.fillRect(0, 0, w, h)
    for (let j = 0; j < 95; j++)
      for (let i = 0; i < 32; i++) {
        const x = i * 6 + (j % 2) * 3,
          y = j * 6
        p.beginPath()
        p.arc(x + 0.4, y + 0.5, 1.2 + rand() * 0.32, 0, TAU)
        p.fillStyle = 'rgba(66,57,48,' + (0.065 + rand() * 0.09) + ')'
        p.fill()
      }
    p.lineJoin = 'round'
    for (const [inset, col, line] of [
      [2, '#54402a6e', 4.2],
      [4.75, '#fffef578', 3.2],
      [10, '#51433559', 2.3],
      [9.3, 'white', 1.37]
    ]) {
      p.strokeStyle = col
      p.lineWidth = line
      if (inset > 7) p.setLineDash([6.2, 5])
      p.strokeRect(inset, inset, w - 2 * inset, h - 2 * inset)
    }
  })
  t.userData.shared = true
  return t
}
export function volleyball(root, rich = false) {
  const o = group(root)
  leather ||= skin()
  const material = matte(0xffffff, { map: leather, roughness: 0.395, vertexColors: true })
  if (rich) {
    material.bumpMap = leather
    material.bumpScale = 0.016
  }
  const vertices = [],
    indices = [],
    uv = [],
    colors = [],
    g = new T.BufferGeometry()
  const n = rich ? 19 : 11,
    m = rich ? 40 : 25
  const roll = (a, n, space) => (a === 0 ? 0 : a === n ? 1 : space + ((1 - 2 * space) * (a - 1)) / (n - 2))
  for (let k = 0; k < 6; k++)
    for (let j = 0; j < 3; j++) {
      const start = vertices.length / 3,
        accent = [0x00bcb5, 0xf97c09, 0xfc7913, 0xfc7121, 0x00b3af, 0x02b3ae][k]
      const col = new T.Color(j === 1 ? accent : 0xfffbf3)
      for (let a = 0; a <= n; a++)
        for (let b = 0; b <= m; b++) {
          const u = roll(a, n, 0.024),
            v = roll(b, m, 0.009),
            U = (j + u) / 3
          const cross = Math.sin(Math.PI * v) * Math.sin(Math.PI * U)
          const warp = cross * (k % 2 ? -0.255 : 0.255)
          const l = Math.tan(((U - 0.5) * Math.PI) / 2) + warp
          const t = Math.tan(((v - 0.5) * Math.PI) / 2)
          const sign = k % 2 ? 1 : -1
          const p = k < 2 ? V(sign, l, t) : k < 4 ? V(t, sign, l) : V(l, t, sign)
          const seam = Math.min(a, n - a, b, m - b)
          p.normalize().multiplyScalar(
            BR *
              (seam === 0
                ? 0.986
                : seam === 1
                  ? 0.997
                  : 1 + 0.004 * Math.sin(u * Math.PI) * Math.sin(v * Math.PI))
          )
          vertices.push(...p.toArray())
          uv.push(u, v)
          const occlusion = seam === 0 ? 0.62 : seam === 1 ? 0.97 : 1
          colors.push(col.r * occlusion, col.g * occlusion, col.b * occlusion)
          if (a && b) {
            const i = start + a * (m + 1) + b,
              A = i - m - 2,
              B = i - 1,
              D = i - m - 1
            if (sign > 0) indices.push(A, B, i, A, i, D)
            else indices.push(A, D, i, A, i, B)
          }
        }
    }
  g.setAttribute('position', new T.Float32BufferAttribute(vertices, 3))
  g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2))
  g.setAttribute('color', new T.Float32BufferAttribute(colors, 3))
  g.setIndex(indices)
  g.computeVertexNormals()
  const sphere = mesh(o, g, material)
  sphere.castShadow = true
  // Different edge subdivisions leave tiny gaps between panels.
  const lining = mesh(o, new T.SphereGeometry(BR * 0.984, 40, 24), 0x827768)
  lining.receiveShadow = false
  return o
}
function shirtNumber(torso, style) {
  const tex = canvasTexture(128, 128, (c) => {
    c.font = 'italic 900 114px Rubik, sans-serif'
    c.textAlign = 'center'
    c.fillStyle = asHex(style.shirt.ink)
    c.fillText(String(style.number), 64, 107, 118)
  })
  for (const s of [-1, 1]) {
    const m = mesh(
      torso,
      new T.PlaneGeometry(style.number > 9 ? 0.294 : 0.235, 0.235),
      flat(0xffffff, { map: tex, transparent: true, alphaTest: 0.4 }),
      0,
      0.15,
      s * 0.215
    )
    m.rotation.y = s < 0 ? Math.PI : 0
  }
}
// The team slot determines the starting direction only. Both peers dress
// a given player from the exact same identifiers.
export function athlete(root, i, p) {
  const home = i === 0
  const style = design(p)
  const { fur, shirt } = style,
    sock = style.human || style.hard ? fur : style.shade
  const jersey = shirt.base,
    headband = shirt.dark
  const model = group(root)
  model.name = style.key
  const anchor = group(model),
    pivot = group(anchor, 0, 0.56, 0),
    body = group(pivot),
    head = group(pivot, 0, 0.524, 0.02)
  const shadow = blob(model, 1.55, 0.56)
  const { tail, back, face } = onCourt(() => ({
    tail: makeTail(pivot, style),
    back: backpack(pivot, style),
    face: characterHead(head, style)
  }))
  face.head.scale.setScalar(style.hard ? 0.00238 : 0.00251)
  tail.scale.setScalar(0.002)
  tail.position.set(0, -0.049, -0.133)
  back.position.set(0, 0.133, -0.175)
  back.scale.setScalar(0.00256)
  oval(body, ink, 0, -0.033, 0, 0.267, 0.17, 0.22)
  cyl(body, jersey, 0, 0.155, 0, 0.201, 0.252, 0.38, 28).scale.z = 0.89
  cyl(body, cream, 0, 0.002, 0, 0.254, 0.26, 0.034, 28).scale.z = 0.89
  cyl(body, cream, 0, 0.3, 0, 0.222, 0.23, 0.038, 26)
  shirtNumber(body, style)
  const arms = [],
    legs = []
  for (const s of [-1, 1]) {
    const arm = group(pivot, 0.193 * s, 0.24, 0)
    bar(arm, fur, [0, 0, 0], [0, -0.34, 0.022], 0.089, 0.078)
    oval(arm, fur, 0, -0.016, 0, 0.089)
    cyl(arm, headband, 0, -0.26, 0.016, 0.092, 0.092, 0.106)
    cyl(arm, cream, 0, -0.26, 0.016, 0.093, 0.093, 0.028)
    oval(arm, sock, 0, -0.375, 0.03, 0.096, 0.114, 0.11)
    oval(arm, sock, -s * 0.05, -0.357, 0.104, 0.054)
    const leg = group(pivot, s * 0.14, -0.09, 0)
    cyl(leg, fur, 0, -0.126, 0, 0.088, 0.069, 0.246)
    cyl(leg, ink, 0, -0.056, 0, 0.129, 0.119, 0.14)
    box(leg, cream, 0.111 * s, -0.056, 0, 0.024, 0.14, 0.044, 0.01)
    cyl(leg, cream, 0, -0.25, 0, 0.082, 0.087, 0.1)
    cyl(leg, jersey, 0, -0.22, 0, 0.084, 0.085, 0.022)
    box(leg, jersey, 0, -0.35, 0.03, 0.208, 0.175, 0.305, 0.078)
    box(leg, cream, 0, -0.366, 0.114, 0.209, 0.138, 0.18, 0.057)
    box(leg, 0xffffff, 0, -0.433, 0.047, 0.226, 0.072, 0.343, 0.034)
    for (let k = 0; k < 2; k++) box(leg, cream, 0, -0.282, 0.063 + k * 0.045, 0.134, 0.02, 0.028, 0.009)
    arms.push(arm)
    legs.push(leg)
  }
  for (const obj of [body, ...arms, ...legs]) fuse(obj, { cast: true })
  anchor.traverse((o) => {
    if (o.isMesh) o.castShadow = true
  })
  const pose = (p, t, win, dt) => {
    const run = Math.min(1, Math.hypot(p.vx, p.vz) / 6)
    const phase = p.stride,
      air = p.air,
      rise = Math.sin(t * 3 + i) * 0.013
    const down = p.dive > 0 ? clamp((0.47 - p.dive) * 11, 0, 1) : clamp(p.recover * 5, 0, 1)
    const jump = air ? clamp((p.y - floorAt(p.x, p.z)) * 4, 0, 1) : 0
    const a = Math.atan2(p.fx, p.fz)
    anchor.rotation.y +=
      Math.atan2(Math.sin(a - anchor.rotation.y), Math.cos(a - anchor.rotation.y)) * Math.min(1, dt * 22)
    anchor.position.set(p.x, p.y + (win ? Math.abs(Math.sin(t * 6)) * 0.43 : 0), p.z)
    pivot.position.y =
      0.56 + (air ? 0 : 0.065 * run * Math.abs(Math.sin(phase))) + rise - down * 0.22 - p.squash * 0.59
    pivot.rotation.x = 0.142 * run + down * 1.35
    pivot.rotation.z = 0.054 * run * Math.sin(phase) - down * 0.11
    head.rotation.x = -0.13 - jump * 0.095 + down * 0.04 + p.impact * 1.15
    head.rotation.y = air ? 0 : 0.065 * Math.cos(t * 2 + i)
    head.rotation.z = win ? 0.18 * Math.sin(t * 7) : 0
    tail.rotation.y = 0.934 + 0.22 * Math.sin(t * 4 + i) + 0.19 * run * Math.cos(phase)
    face.animate(t + i * 0.813, 0)
    back.rotation.x = 0.21 * Math.sin(t * 8) + jump * 0.33
    tail.rotation.x = 0.16 * Math.sin(t * 4) + 0.24 * jump
    for (let k = 0; k < 2; k++) {
      const s = k ? 1 : -1
      legs[k].rotation.x = (air ? 0.41 * s + 0.21 : 0.87 * run * s * Math.sin(phase)) * (1 - down)
      legs[k].rotation.z = s * (0.12 + 0.18 * jump)
      arms[k].rotation.z =
        s * (win ? 2.7 : 0.3 + 0.135 * Math.cos(t * 3) + jump * (k ? 2.34 : 1.43)) * (1 - down * 0.78)
      arms[k].rotation.x = down ? -2.9 : air ? -0.23 : -run * s * 0.97 * Math.sin(phase)
    }
    const h = floorAt(p.x, p.z)
    shadow.position.set(p.x, h + 0.017, p.z)
    shadow.rotation.order = 'YXZ'
    shadow.quaternion.setFromUnitVectors(
      V(0, 0, 1),
      V(
        h ? (floorAt(p.x - 0.01, p.z) - h) * 100 : 0,
        1,
        h ? (floorAt(p.x, p.z - 0.01) - h) * 100 : 0
      ).normalize()
    )
    shadow.material.opacity = 0.55 - 0.23 * jump
  }
  anchor.rotation.y = home ? Math.PI : 0
  return { model, anchor, shadow, pose, style }
}
