import { T, group, mesh, matte, oval, box, cyl, tri, pipe, canvasTexture } from './kit.js'
import { metal, seal, disk, torus } from './detail.js'
import { rng } from './sim.js'

// At the title screen we stand on a courtside deck. The low rail leaves a
// clear sightline through the fishing net towards the water and the street.
export function veranda(root) {
  const g = group(root)
  const texture = canvasTexture(768, 768, (p, w, h) => {
    const rand = rng(9871),
      img = p.createImageData(w, h)
    for (let j = 0; j < w * h * 4; j += 4) {
      const v = 255 - (rand() * 0.56 + rand() * 0.44) * 37
      img.data[j] = img.data[j + 1] = img.data[j + 2] = v
      img.data[j + 3] = 255
    }
    p.putImageData(img, 0, 0)
  })
  texture.wrapS = texture.wrapT = T.RepeatWrapping
  texture.repeat.set(3.85, 3.15)
  const surface = matte(0xffffff, { map: texture, roughness: 0.85 })
  const mat = mesh(g, new T.PlaneGeometry(13.868, 10.559).rotateX(-Math.PI / 2), surface, 0, 0, -0.4985)
  const frame = group(g),
    span = 7.532
  const net = group(g, 0, 0, -6.432)
  const metalEdge = metal('chrome'),
    pitch = 0x1c2a40
  const a = 0.218,
    n = 22
  for (const s of [-1, 1]) {
    const post = group(net, s * a * n, 0, 0)
    box(post, 0xb57438, 0, 1.076, 0, 0.152, 2.135, 0.153, 0.024)
    box(post, 0xdda364, 0, 2.155, 0, 0.177, 0.107, 0.181, 0.022)
    box(post, metalEdge, 0, 2.211, 0, 0.182, 0.03, 0.182, 0.012)
    box(post, metalEdge, 0, 0.164, 0, 0.183, 0.343, 0.188, 0.021)
    box(post, metalEdge, 0, 0.042, 0, 0.298, 0.063, 0.288, 0.02)
    for (const y of [0.12, 0.264, 1.984]) {
      box(post, pitch, 0, y, 0, 0.19, 0.027, 0.193, 0.012)
      oval(post, metalEdge, 0, y, 0.093, 0.031, 0.032, 0.018, 10)
    }
    {
      const t = s * a * n
      const point = (u) => [t + s * 2.57 * u, 2.03 - 0.473 * u - 0.285 * Math.sin(u * Math.PI), 0]
      pipe(net, 0xffefce, [point(0), point(0.25), point(0.5), point(0.75), point(1)], 0.018, 15, 7)
      for (let k = 0; k < 7; k++) {
        const base = point((k + 0.5) / 7)
        tri(
          net,
          [0xffb823, 0x16c5be, 0xfff4cb, 0xff6738][k % 4],
          point((k + 0.115) / 7),
          point((k + 0.885) / 7),
          [base[0] + s * 0.051, base[1] - 0.456, 0.032]
        )
      }
    }
    const w = 7.367
    box(net, 0xab6c33, s * w, 0.785, 0, 0.137, 1.585, 0.16, 0.02)
    box(net, 0xffefce, s * w, 1.536, 0, 0.161, 0.077, 0.169, 0.016)
    box(net, metalEdge, s * w, 0.101, 0, 0.17, 0.237, 0.202, 0.013)
    box(frame, 0xeeb76d, s * 6.958, 0.011, -0.502, 0.073, 0.04, 10.523)
    box(frame, 0x8b4726, s * 7.228, -0.282, -0.512, 0.601, 0.531, 10.693)
    for (let k = 0; k < 31; k++) {
      const z = -5.601 + 0.34 * k
      box(frame, k % 3 ? 0xd39966 : 0xeac292, 7.222 * s, -0.011, z, 0.577, 0.037, 0.336)
    }
    for (let k = 0; k <= 5; k++) {
      const z = -6.432 + 2.316 * k
      const x = s * w
      if (k) {
        cyl(frame, 0xae643a, x, 0.304, z, 0.061, 0.074, 0.717, 9)
        cyl(frame, 0xfff3be, x, 0.673, z, 0.079, 0.079, 0.061, 9)
      }
      if (k > 0)
        pipe(
          frame,
          0xffe5aa,
          [
            [x, k === 1 ? 0.781 : 0.612, z - 2.316],
            [x, 0.419, z - 1.16],
            [x, 0.611, z]
          ],
          0.02,
          11,
          7
        )
      if (k === 2 || k === 4) {
        const ring = torus(frame, 0xe44224, s * (w + 0.061), 0.347, z, 0.204, 0.062)
        ring.rotation.y = Math.PI / 2
      }
    }
    for (let j = 0; j < 3; j++) {
      const p = 4.1 + j * 0.176
      box(frame, j % 2 ? 0xffe9c4 : 0xfff8ed, s * p, 0.0022, 0, 0.031, 0.004, 9.57)
    }
  }
  const spanW = a * n * 2
  for (let j = 0; j <= 9; j++) {
    const y = 0.107 + j * 0.212
    const rope = j === 9 || !j
    box(net, rope ? 0xfff7db : pitch, 0, y, 0, spanW, rope ? 0.061 : 0.013, rope ? 0.048 : 0.014)
  }
  for (let j = 1 - n; j < n; j++) box(net, pitch, j * a, 1.066, 0, 0.015, 1.916, 0.014)
  box(frame, 0x724b39, 0, -0.394, -0.897, 15.068, 0.712, 12.934, 0.085)
  box(frame, 0x222c48, 0, -0.353, -0.897, 15.078, 0.174, 12.944, 0.063)
  for (let j = 0; j < 10; j++) {
    const z = j < 7 ? -7.218 + j * 0.223 : 4.918 + (j - 7) * 0.232
    for (let i = 0; i < 5; i++) {
      const x = (i - 2) * 3.011
      box(
        frame,
        [0xdba470, 0xe1bb91, 0xc58c5c, 0xecba80][(j + 2 * i + 44) % 4],
        x,
        -0.021,
        z,
        3.003,
        0.044,
        0.222,
        0.004
      )
      for (let s of [-1, 1]) disk(frame, 0x724e39, x + s * 1.442, 0.0026, z, 0.014, 0.004, 7)
    }
  }
  box(frame, 0xfff6dd, 0, 0.001, -5.032, 13.833, 0.003, 0.128)
  box(frame, 0xfff6dd, 0, 0.001, -3.31, 13.833, 0.003, 0.081)
  for (let i = -1; i <= 1; i++) {
    box(frame, 0xfff9de, i * 6.912, 0.0022, -4.16, 0.068, 0.003, 1.71)
    if (i) box(frame, 0xfff9de, i * 4.08, 0.0014, 0.711, 0.085, 0.003, 8.04)
  }
  seal(frame, true, true)
  seal(net, true, true)
  return (c) => surface.color.set(c.near)
}
