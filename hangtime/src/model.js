// Low-allocation scenery builder. A window frame is a block in the same
// indexed buffer as its house. Local coordinates use metres in miniature.
import { T, TAU, mesh, canvasTexture, flat } from './kit.js'
import { rng } from './sim.js'
import { label } from './detail.js'
export const GLOW = 1,
  BRICK = 2,
  GRASS = 3,
  PAVE = 4,
  WOOD = 5,
  GLASS = 6,
  LEAF = 7,
  SLATE = 8,
  SNOW = 9,
  WATER = 10
export const HALF = Math.PI / 2
export const both = [-1, 1]
const plus = (p, v, k = 1) => [p[0] + v[0] * k, p[1] + v[1] * k, p[2] + v[2] * k]
const diff = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const unit = (v) => {
  const k = 1 / (Math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) || 1)
  return [v[0] * k, v[1] * k, v[2] * k]
}
export const tint = (c, k) =>
  (Math.min(255, (c >> 16) * k) << 16) |
  (Math.min(255, ((c >> 8) & 255) * k) << 8) |
  Math.min(255, (c & 255) * k) |
  0
export const mix = (a, b, k) => a + (b - a) * k
export const gradTint = (c, d, k) =>
  (mix(c >> 16, d >> 16, k) << 16) |
  (mix((c >> 8) & 255, (d >> 8) & 255, k) << 8) |
  mix(c & 255, d & 255, k) |
  0
// Keep positions, per-face normals and finish codes packed while building.
// The maximum page leaves room for one last quad in the 16-bit index range.
const page = 65532
class Buffer {
  constructor(parent, material, seed, water = false) {
    this.water = water
    this.r = rng(seed)
    this.parent = parent
    this.material = material
    this.count = this.cursor = this.capacity = this.suffix = 0
  }
  grow() {
    const n = Math.min(page, Math.max(512, this.capacity * 2))
    const resize = (Type, components, prev) => {
      const a = new Type(n * components)
      if (prev) a.set(prev)
      return a
    }
    this.pos = resize(Float32Array, 3, this.pos)
    this.normals = resize(Int8Array, 3, this.normals)
    this.colors = resize(Uint8Array, 4, this.colors)
    this.index = resize(Uint16Array, 2, this.index)
    if (this.water) this.fine = resize(Uint16Array, 2, this.fine)
    this.capacity = n
  }
  emit(c, f, p, q, r, s) {
    const count = s ? 4 : 3
    if (this.count + count > page) this.save()
    if (this.count + count > this.capacity) this.grow()
    const { pos, colors, normals, count: i } = this
    const normal = cross(diff(q, p), diff(r, p))
    const n = unit(normal)
    const nx = Math.round(n[0] * 127),
      ny = Math.round(n[1] * 127),
      nz = Math.round(n[2] * 127)
    const R = c >> 16,
      G = (c >> 8) & 255,
      B = c & 255
    for (let j = 0; j < count; j++) {
      const a = j === 0 ? p : j === 1 ? q : j === 2 ? r : s
      const k = 3 * (i + j),
        l = 4 * (i + j)
      pos[k] = a[0]
      pos[k + 1] = a[1]
      pos[k + 2] = a[2]
      colors[l] = R
      colors[l + 1] = G
      colors[l + 2] = B
      colors[l + 3] = f
      // Curved parts supply a vertex normal. Retain a little of the face
      // normal so small facets still catch the light. No extra GPU buffer.
      if (a.length === 6) {
        normals[k] = Math.round(nx * 0.22 + a[3] * 0.78)
        normals[k + 1] = Math.round(ny * 0.22 + a[4] * 0.78)
        normals[k + 2] = Math.round(nz * 0.22 + a[5] * 0.78)
      } else {
        normals[k] = nx
        normals[k + 1] = ny
        normals[k + 2] = nz
      }
    }
    // Omit the tiniest trim from the rippled 640 px mirror. Put those
    // faces last in the same index buffer. The primary view uses every face.
    const small = this.water && normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2 < 0.009216
    const index = small ? this.fine : this.index
    let t = small ? this.suffix : this.cursor
    index[t++] = i
    index[t++] = i + 1
    index[t++] = i + 2
    if (s) {
      index[t++] = i
      index[t++] = i + 2
      index[t++] = i + 3
    }
    if (small) this.suffix = t
    else this.cursor = t
    this.count += count
  }
  save() {
    if (!this.count) return
    const g = new T.BufferGeometry()
    g.setAttribute('position', new T.BufferAttribute(this.pos.slice(0, 3 * this.count), 3))
    g.setAttribute('tint', new T.BufferAttribute(this.colors.slice(0, 4 * this.count), 4, true))
    g.setAttribute('normal', new T.BufferAttribute(this.normals.slice(0, 3 * this.count), 3, true))
    const visible = this.cursor,
      total = this.cursor + this.suffix
    if (this.suffix) this.index.set(this.fine.subarray(0, this.suffix), visible)
    g.setIndex(new T.BufferAttribute(this.index.slice(0, total), 1))
    g.computeBoundingSphere()
    const m = mesh(this.parent, g, this.material)
    m.layers.enable(7)
    if (visible) m.layers.enable(5)
    if (this.suffix)
      m.onBeforeRender = (_renderer, _scene, camera) => {
        g.setDrawRange(0, camera.userData.reflection ? visible : total)
      }
    this.count = this.cursor = this.capacity = this.suffix = 0
    this.pos = this.colors = this.index = this.normals = this.fine = null
  }
}

// Aerial shots need the entire district. A match needs only the visible
// streets. Cells get wider toward the horizon to bound the draw-call cost.
// Streets and other long faces share a separate batch, so their bounds never
// force the renderer to draw a whole block that's behind the camera.
function interval(v) {
  const d = Math.abs(v)
  const k = d < 21 ? 0 : d < 52 ? 1 : 2
  return v < 0 ? 2 - k : 3 + k
}
class DistrictBuffer extends Buffer {
  cells = []
  emit(c, f, p, q, r, s) {
    const i =
      Math.abs(p[0] - r[0]) + Math.abs(p[2] - r[2]) > 22
        ? 36
        : 6 * interval((p[0] + r[0]) * 0.5) + interval((p[2] + r[2]) * 0.5)
    const cell = (this.cells[i] ||= new Buffer(this.parent, this.material, 0, this.water))
    cell.emit(c, f, p, q, r, s)
  }
  save() {
    for (const cell of this.cells) cell?.save()
    this.cells.length = 0
  }
}
export class Parts {
  constructor(buf, x = 0, y = 0, z = 0, yaw = 0, scale = 1) {
    this.buf = buf
    this.r = buf.r
    this.x = x
    this.y = y
    this.z = z
    this.yaw = yaw
    this.scale = scale
    this.sin = Math.sin(yaw) * scale
    this.cos = Math.cos(yaw) * scale
  }
  pick(seq) {
    return seq[(this.r() * seq.length) | 0]
  }
  pt(x, y, z) {
    return [
      this.x + x * this.cos + z * this.sin,
      this.y + y * this.scale,
      this.z + z * this.cos - x * this.sin
    ]
  }
  curved(x, y, z, nx, ny, nz) {
    const k = 127 / (this.scale * Math.hypot(nx, ny, nz) || 1)
    return [
      this.x + x * this.cos + z * this.sin,
      this.y + y * this.scale,
      this.z + z * this.cos - x * this.sin,
      (nx * this.cos + nz * this.sin) * k,
      ny * this.scale * k,
      (nz * this.cos - nx * this.sin) * k
    ]
  }
  at(x = 0, y = 0, z = 0, yaw = 0, scale = 1) {
    return new Parts(this.buf, ...this.pt(x, y, z), yaw + this.yaw, scale * this.scale)
  }
  quad(c, a, b, d, e, f = 0) {
    this.buf.emit(c, f, this.pt(...a), this.pt(...b), this.pt(...d), this.pt(...e))
  }
  tri(c, a, b, d, f = 0) {
    this.buf.emit(c, f, this.pt(...a), this.pt(...b), this.pt(...d))
  }
  // vertical face, positive local Z. Small surface details still have parallax.
  pane(c, x, y, z, w, h, f = 0) {
    const a = w * 0.5,
      b = h * 0.5
    this.buf.emit(
      c,
      f,
      this.pt(x - a, y - b, z),
      this.pt(x + a, y - b, z),
      this.pt(x + a, y + b, z),
      this.pt(x - a, y + b, z)
    )
  }
  plane(c, x, y, z, w, d, f = 0) {
    const a = w * 0.5,
      b = d * 0.5
    this.buf.emit(
      c,
      f,
      this.pt(x - a, y, z + b),
      this.pt(x + a, y, z + b),
      this.pt(x + a, y, z - b),
      this.pt(x - a, y, z - b)
    )
  }
  block(c, x, y, z, w, h, d, f = 0) {
    const a = w * 0.5,
      b = h * 0.5,
      k = d * 0.5
    this.solid(
      c,
      f,
      this.pt(x - a, y - b, z + k),
      this.pt(x + a, y - b, z + k),
      this.pt(x + a, y - b, z - k),
      this.pt(x - a, y - b, z - k),
      this.pt(x - a, y + b, z + k),
      this.pt(x + a, y + b, z + k),
      this.pt(x + a, y + b, z - k),
      this.pt(x - a, y + b, z - k)
    )
  }
  solid(c, f, a, b, d, e, g, h, j, k) {
    const B = this.buf
    B.emit(c, f, a, b, h, g)
    B.emit(c, f, b, d, j, h)
    B.emit(c, f, d, e, k, j)
    B.emit(c, f, e, a, g, k)
    B.emit(c, f, g, h, j, k)
    B.emit(c, f, e, d, b, a)
  }
  beam(c, p, q, width, thick = width, f = 0) {
    const u = unit(diff(q, p)),
      vx = unit(cross(u, Math.abs(u[2]) < 0.97 ? [0, 0, 1] : [1, 0, 0])),
      vz = cross(vx, u)
    const t = (a, i, k) => this.pt(...plus(plus(a, vx, i * width * 0.5), vz, k * thick * 0.5))
    this.solid(
      c,
      f,
      t(p, -1, 1),
      t(p, 1, 1),
      t(p, 1, -1),
      t(p, -1, -1),
      t(q, -1, 1),
      t(q, 1, 1),
      t(q, 1, -1),
      t(q, -1, -1)
    )
  }
  // Horizontal sections specified bottom to top as [height, radiusX, radiusZ].
  turn(c, x, y, z, sections, n = 12, f = 0, spin = 0, smooth = false) {
    const b = this.buf
    let back, prev
    for (let j = 0; j < sections.length; j++) {
      const [dy, rx, rz = rx, tint = c] = sections[j]
      const ring = []
      if (!rx) ring.push(smooth ? this.curved(x, y + dy, z, 0, j ? 1 : -1, 0) : this.pt(x, y + dy, z))
      else {
        const lower = sections[j - 1] || sections[j]
        const upper = sections[j + 1] || sections[j]
        const dh = upper[0] - lower[0]
        for (let i = 0; i < n; i++) {
          const a = (i * TAU) / n + spin
          const sx = Math.sin(a),
            sz = Math.cos(a)
          const px = x + rx * sx,
            pz = z + rz * sz
          ring.push(
            smooth
              ? this.curved(px, y + dy, pz, dh * sx, lower[1] - upper[1], (dh * sz * rx) / rz)
              : this.pt(px, y + dy, pz)
          )
        }
      }
      if (back) {
        for (let i = 0; i < n; i++) {
          const j = (i + 1) % n
          if (!rx) b.emit(tint, f, back[i], back[j], ring[0])
          else if (!prev) b.emit(tint, f, back[0], ring[j], ring[i])
          else b.emit(tint, f, back[i], back[j], ring[j], ring[i])
        }
      }
      back = ring
      prev = rx
    }
  }
  tower(c, x, y, z, a, b, h, n = 10, f = 0) {
    this.turn(c, x, y, z, [[-h * 0.5, b], [h * 0.5, a], ...(a ? [[h * 0.5, 0]] : [])], n, f)
  }
  stone(c, x, y, z, a, b = a, d = a, n = 6, f = 0) {
    if (f === LEAF && n > 5) {
      // Stagger and jitter each crown, including the silhouette. Use local
      // trigonometric noise so increasing detail never moves another tree.
      const spin = this.r() * TAU
      const bottom = this.curved(x, y - b, z, 0, -1, 0)
      const top = this.curved(x, y + b, z, 0, 1, 0)
      let back
      for (let j = 0; j < 4; j++) {
        const ring = []
        for (let k = 0; k < n; k++) {
          const q = (k * TAU) / n + spin + j * 0.385
          const r = [0.68, 0.932, 1, 0.745][j] * (1 + 0.095 * Math.sin(k * 5.11 + j + x * 0.73))
          const nx = Math.sin(q) * r,
            nz = Math.cos(q) * r
          const ny = (j - 1.5) * 0.493 + 0.106 * Math.cos(k * 8.5 + z + j * 0.53)
          ring.push(this.curved(x + nx * a, y + ny * b, z + nz * d, nx / a, ny / b, nz / d))
        }
        for (let k = 0; k < n; k++) {
          const l = (k + 1) % n
          if (back) {
            this.buf.emit(c, f, back[k], back[l], ring[k])
            this.buf.emit(c, f, ring[l], ring[k], back[l])
          } else this.buf.emit(c, f, bottom, ring[l], ring[k])
          if (j === 3) this.buf.emit(c, f, ring[k], ring[l], top)
        }
        back = ring
      }
      return
    }
    this.turn(
      c,
      x,
      y,
      z,
      [
        [-b, 0],
        [-0.37 * b, a * 0.86, d * 0.86],
        [0.39 * b, a, d],
        [b, 0]
      ],
      n,
      f,
      this.r() * TAU,
      f === LEAF || f === SNOW
    )
  }
  round(c, x, y, z, a, b = a, d = a, n = 9, k = 6, f = 0) {
    const sections = [[-b, 0]]
    for (let j = 1; j < k; j++) {
      const theta = (j / k - 0.5) * Math.PI
      sections.push([Math.sin(theta) * b, Math.cos(theta) * a, Math.cos(theta) * d])
    }
    sections.push([b, 0])
    this.turn(c, x, y, z, sections, n, f, 0, true)
  }
  oval(c, x, y, z, a, b, n = 18, f = 0) {
    this.turn(
      c,
      x,
      y,
      z,
      [
        [0, a, b],
        [0, 0]
      ],
      n,
      f
    )
  }
  arch(c, x, y, z, r, t, depth, n = 24, begin = 0, end = TAU, f = 0) {
    const p = (a) => [x + Math.cos(a) * r, y + Math.sin(a) * r, z]
    let a = p(begin)
    for (let i = 1; i <= n; i++) {
      const b = p(mix(begin, end, i / n))
      this.beam(c, a, b, t, depth, f)
      a = b
    }
  }
  // Wide strokes with mitered joins for paths, kerbstones, tracks and bridges.
  path(c, pts, w, y, f = 0, offset = 0) {
    const seg = pts.slice(1).map((p, i) => unit([pts[i][1] - p[1], 0, p[0] - pts[i][0]]))
    let edge
    for (let i = 0; i < pts.length; i++) {
      const a = seg[Math.max(0, i - 1)],
        b = seg[Math.min(i, seg.length - 1)],
        v = unit(plus(a, b))
      const k = 1 / Math.max(0.36, v[0] * a[0] + v[2] * a[2])
      const [x, z] = pts[i],
        pair = both.map((s) =>
          this.pt(x + v[0] * k * (offset + (s * w) / 2), y, z + v[2] * k * (offset + (s * w) / 2))
        )
      if (edge) this.buf.emit(c, f, edge[1], pair[1], pair[0], edge[0])
      edge = pair
    }
  }
  sign(txt, x, y, z, w, h, col = '#fcf9e4', back = null, weight = 830, font = 0.82) {
    const px = Math.min(1024, Math.max(64, Math.round((w / h) * 128)))
    const tex = canvasTexture(px, 128, (p, ww, hh) => {
      if (back) {
        p.fillStyle = back
        p.fillRect(0, 0, ww, hh)
      }
      label(p, txt, ww * 0.5, hh * 0.515, font * hh, col, 'center', weight, ww * 0.95)
    })
    const t = mesh(
      this.buf.parent,
      new T.PlaneGeometry(w * this.scale, h * this.scale),
      flat(0xffffff, { map: tex, alphaTest: 0.35 }),
      ...this.pt(x, y, z)
    )
    t.rotation.y = this.yaw
    t.layers.enable(5)
    return t
  }
  end() {
    this.buf.save()
  }
}
export const start = (root, m, seed = 6768) => new Parts(new Buffer(root, m, seed))
export const district = (root, m, seed, water) => new Parts(new DistrictBuffer(root, m, seed, water))
