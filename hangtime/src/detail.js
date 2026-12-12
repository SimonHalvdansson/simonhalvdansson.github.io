// Small manufacturing helpers for the court sets. All dimensions are relative
// to the 13.4 unit span of a net. Keep a separate batch for each moving part.
import { T, V, TAU, box, bar, oval, cyl, mesh, group, matte, flat, canvasTexture } from './kit.js'
import { rng } from './sim.js'

const caps = new Map()
function studio(kind) {
  if (caps.has(kind)) return caps.get(kind)
  const palette = {
    brass: [
      '#503331',
      '#74402d',
      '#c68032',
      '#fff1ab',
      '#9b5225',
      '#3a2120',
      '#fec569',
      '#f6af47',
      '#fff5c2',
      '#99522b'
    ],
    chrome: [
      '#473f4c',
      '#6b778e',
      '#becae3',
      '#ffffff',
      '#617285',
      '#202938',
      '#9aafd4',
      '#cbd8ea',
      '#fffefc',
      '#516480'
    ],
    copper: [
      '#4f2235',
      '#954262',
      '#ff967d',
      '#fff7c6',
      '#aa4878',
      '#451933',
      '#e87e68',
      '#fba47c',
      '#fff7de',
      '#ac5b6d'
    ],
    steel: [
      '#10172c',
      '#202542',
      '#4b596c',
      '#66738f',
      '#1b2136',
      '#0a1223',
      '#1c2744',
      '#596780',
      '#aabbd2',
      '#26355c'
    ]
  }[kind]
  const t = canvasTexture(256, 256, (p, w, h) => {
    const g = p.createLinearGradient(0, h, 0, 0)
    const stops = [0, 0.17, 0.34, 0.44, 0.475, 0.49, 0.54, 0.67, 0.89, 1]
    palette.forEach((color, i) => g.addColorStop(stops[i], color))
    p.fillStyle = g
    p.fillRect(0, 0, w, h)
    p.globalCompositeOperation = 'screen'
    for (const [x, y, r, a] of [
      [60, 51, 85, 0.63],
      [211, 96, 40, 0.37],
      [183, 187, 28, 0.33],
      [57, 57, 14, 0.91]
    ]) {
      const g = p.createRadialGradient(x, y, 0, x, y, r)
      g.addColorStop(0, 'rgba(255,255,255,' + a + ')')
      g.addColorStop(1, 'rgba(255,255,255,0)')
      p.fillStyle = g
      p.fillRect(0, 0, w, h)
    }
  })
  caps.set(kind, t)
  return t
}
export function metal(kind = 'brass') {
  const m = new T.MeshMatcapMaterial({ matcap: studio(kind) })
  m.userData.finish = kind
  return m
}
export const gold = () => metal('brass')
export const silver = () => metal('chrome')

export function shape(w, h, r) {
  const a = -w / 2,
    b = -h / 2,
    c = w / 2,
    d = h / 2
  r = Math.min(r, w / 2, h / 2)
  const s = new T.Shape()
  s.moveTo(a + r, b)
  s.lineTo(c - r, b)
  s.absarc(c - r, b + r, r, -Math.PI / 2, 0, false)
  s.lineTo(c, d - r)
  s.absarc(c - r, d - r, r, 0, Math.PI / 2, false)
  s.lineTo(a + r, d)
  s.absarc(a + r, d - r, r, Math.PI / 2, Math.PI, false)
  s.lineTo(a, b + r)
  s.absarc(a + r, b + r, r, Math.PI, Math.PI * 1.5, false)
  s.closePath()
  return s
}
export function slab(root, c, x, y, z, w, h, d, r = 0.15, bevel = 0.018) {
  const g = new T.ExtrudeGeometry(shape(w - 2 * bevel, h - 2 * bevel, r - bevel), {
    depth: d - 2 * bevel,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 3,
    curveSegments: 6,
    steps: 1
  })
  g.translate(0, 0, -d / 2 + bevel)
  return mesh(root, g, c, x, y, z)
}
export function face(root, map, x, y, z, w, h, r = 0, opts = {}) {
  const g = r ? new T.ShapeGeometry(shape(w, h, r), 9) : new T.PlaneGeometry(w, h)
  if (r) {
    const v = g.attributes.position,
      uv = g.attributes.uv
    for (let j = 0; j < v.count; j++) uv.setXY(j, v.getX(j) / w + 0.5, v.getY(j) / h + 0.5)
  }
  return mesh(root, g, flat(0xffffff, { map, ...opts }), x, y, z)
}
export function grad(p, x, y, X, Y, ...colors) {
  const g = p.createLinearGradient(x, y, X, Y)
  colors.forEach((c, i) => g.addColorStop(i / (colors.length - 1), c))
  return g
}
export function rounded(p, x, y, w, h, r, color) {
  p.fillStyle = color
  p.beginPath()
  if (p.roundRect) p.roundRect(x, y, w, h, r)
  else p.rect(x, y, w, h)
  p.fill()
}
export function label(p, txt, x, y, size, color, align = 'center', weight = 750, max = 4096, italic = false) {
  p.textAlign = align
  p.textBaseline = 'middle'
  p.font = (italic ? 'italic ' : '') + weight + ' ' + size + 'px Rubik, sans-serif'
  p.fillStyle = color
  p.fillText(txt, x, y, max)
}
export function disk(root, c, x, y, z, r, h = 0.05, n = 24) {
  return cyl(root, c, x, y, z, r, r, h, n)
}
export function torus(root, c, x, y, z, r, b, flatRing = false, n = 28) {
  const a = mesh(root, new T.TorusGeometry(r, b, 7, n), c, x, y, z)
  if (flatRing) a.rotation.x = Math.PI / 2
  return a
}
export function rock(root, c, x, y, z, a, b = a, d = a, segments = 0) {
  const o = mesh(root, new T.IcosahedronGeometry(1, segments), c, x, y, z)
  o.scale.set(a, b, d)
  return o
}
export function small(root, c, x, y, z, a, b = a, d = a) {
  return oval(root, c, x, y, z, a, b, d, 10)
}
export function block(root, c, x, y, z, w, h, d) {
  return box(root, c, x, y, z, w, h, d)
}
export function tube(root, c, p, q, r, h = r, n = 6) {
  return bar(root, c, p, q, r, h, n)
}
export function beam(root, c, p, q, w, d = w) {
  const a = V(...p),
    b = V(...q),
    dir = b.clone().sub(a)
  const m = box(root, c, ...a.add(b).multiplyScalar(0.5).toArray(), w, dir.length(), d)
  m.quaternion.setFromUnitVectors(V(0, 1, 0), dir.normalize())
  return m
}

// Distance-faded contact patches on scenery outside the high resolution
// shadow frustum. All patches in a scenery batch share one transparent pass.
export function shade(root, x, y, z, w, d, alpha = 0.55, color = 0x15102a) {
  const g = new T.PlaneGeometry(w, d, 8, 8).rotateX(-Math.PI / 2)
  const v = g.attributes.uv,
    cols = [],
    c = new T.Color(color)
  for (let i = 0; i < v.count; i++) {
    const k = Math.max(0, 1 - 4 * ((v.getX(i) - 0.5) ** 2 + (v.getY(i) - 0.5) ** 2))
    cols.push(c.r, c.g, c.b, k * k * alpha)
  }
  g.setAttribute('color', new T.Float32BufferAttribute(cols, 4))
  const m = flat(0xffffff, { transparent: true, vertexColors: true, depthWrite: false })
  m.userData.finish = 'shade'
  const o = mesh(root, g, m, x, y, z)
  o.renderOrder = -5
  return o
}
export function halo(root, x, y, z, color, size, opacity = 0.8) {
  const o = group(root, x, y, z)
  o.userData.spark = { color, size, opacity }
  return o
}
function sparks(root, items) {
  if (!items.length) return
  const geom = new T.BufferGeometry(),
    pos = [],
    coords = [],
    colors = [],
    indices = []
  for (const { pt, rad, color, opacity } of items) {
    const k = pos.length / 3
    const c = new T.Color(color)
    for (const [u, v] of [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1]
    ]) {
      pos.push(...pt)
      coords.push(u, v, rad)
      colors.push(c.r, c.g, c.b, opacity)
    }
    indices.push(k, k + 1, k + 2, k, k + 2, k + 3)
  }
  for (const [name, attr, size] of [
    ['position', pos, 3],
    ['corner', coords, 3],
    ['tint', colors, 4]
  ])
    geom.setAttribute(name, new T.Float32BufferAttribute(attr, size))
  geom.setIndex(indices)
  const m = new T.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: T.AdditiveBlending,
    vertexShader: `attribute vec3 corner; attribute vec4 tint; varying vec4 col; varying vec2 q;
      void main(){q=corner.xy;col=tint;vec4 p=modelViewMatrix*vec4(position,1.);
      float s=length(modelMatrix[0].xyz)*corner.z;
      p.xy+=q*s;p.z+=.12*s;gl_Position=projectionMatrix*p;}`,
    fragmentShader: `varying vec2 q;varying vec4 col;
      void main(){float s=dot(q,q);if(s>1.)discard;
      float f=pow(max(0.,1.-sqrt(s)),2.3);
      gl_FragColor=vec4(col.rgb,col.a*f);
      #include <colorspace_fragment>
      }`
  })
  const o = mesh(root, geom, m)
  o.renderOrder = 5
  o.frustumCulled = false
}

// Collapse visible rigid pieces by finish, retaining indices. Material colors
// become vertex colors. Mounted displays, fabric and moving joints stay separate.
export function seal(root, cast = false, receive = false) {
  const batches = new Map(),
    lights = []
  root.updateWorldMatrix(true, true)
  const inv = root.matrixWorld.clone().invert()
  const mat = new T.Matrix4(),
    p = V(),
    n = V(),
    nm = new T.Matrix3()
  root.traverse((o) => {
    if (o === root) return
    if (o.userData.spark) {
      mat.multiplyMatrices(inv, o.matrixWorld)
      const { color, size, opacity } = o.userData.spark
      lights.push({
        pt: p.setFromMatrixPosition(mat).toArray(),
        rad: size * p.setFromMatrixScale(mat).x,
        color,
        opacity
      })
      return
    }
    const m = o.material
    if (!o.isMesh || !m || m.map || Array.isArray(m) || m.userData.batched || o.userData.loose) return
    const key =
      m.userData.finish ||
      (m.transparent || m.vertexColors
        ? ''
        : m.isMeshStandardMaterial
          ? 'matte'
          : m.isMeshBasicMaterial
            ? 'bright'
            : '')
    if (!key) return
    if (!batches.has(key)) batches.set(key, [])
    batches.get(key).push(o)
  })
  for (const [key, parts] of batches) {
    let count = 0,
      ind = 0
    for (const { geometry: g } of parts) {
      count += g.attributes.position.count
      ind += g.index?.count ?? g.attributes.position.count
    }
    const geo = new T.BufferGeometry(),
      a = new Float32Array(count * 3),
      b = new Float32Array(count * 3),
      stride = key === 'shade' ? 4 : 3,
      c = new Float32Array(count * stride),
      indices = count > 65535 ? new Uint32Array(ind) : new Uint16Array(ind)
    let i = 0,
      j = 0
    const disposed = new Set()
    for (const o of parts) {
      const g = o.geometry,
        v = g.attributes.position,
        nor = g.attributes.normal,
        attr = g.attributes.color
      mat.multiplyMatrices(inv, o.matrixWorld)
      nm.getNormalMatrix(mat)
      const col = o.material.color
      const start = i
      for (let k = 0; k < v.count; k++, i++) {
        p.fromBufferAttribute(v, k)
          .applyMatrix4(mat)
          .toArray(a, i * 3)
        if (nor)
          n.fromBufferAttribute(nor, k)
            .applyNormalMatrix(nm)
            .toArray(b, i * 3)
        if (attr) {
          c[i * stride] = attr.getX(k)
          c[i * stride + 1] = attr.getY(k)
          c[i * stride + 2] = attr.getZ(k)
          if (stride === 4) c[i * 4 + 3] = attr.getW(k)
        } else col.toArray(c, i * stride)
      }
      if (g.index) for (let k = 0; k < g.index.count; k++) indices[j++] = start + g.index.getX(k)
      else for (let k = 0; k < v.count; k++) indices[j++] = start + k
      o.removeFromParent()
      disposed.add(o.material)
      disposed.add(g)
    }
    geo.setAttribute('position', new T.BufferAttribute(a, 3))
    geo.setAttribute('normal', new T.BufferAttribute(b, 3))
    geo.setAttribute('color', new T.BufferAttribute(c, stride))
    geo.setIndex(new T.BufferAttribute(indices, 1))
    const m =
      key === 'bright'
        ? flat(0xffffff)
        : key === 'matte'
          ? matte(0xffffff, { roughness: 0.7 })
          : parts[0].material.clone()
    m.vertexColors = true
    m.needsUpdate = true
    m.userData.batched = true
    const merged = mesh(root, geo, m)
    merged.castShadow = cast && key !== 'shade' && key !== 'bright'
    merged.receiveShadow = receive && key === 'matte'
    if (key === 'shade') merged.renderOrder = -5
    for (const v of disposed) v.dispose()
  }
  sparks(root, lights)
  function prune(g) {
    for (let i = g.children.length - 1; i >= 0; i--) {
      const ch = g.children[i]
      if (ch.isGroup) {
        prune(ch)
        if (!ch.children.length) ch.removeFromParent()
      }
    }
  }
  prune(root)
  return root
}

export function lamp(root, x, y, z, size = 1, warm = 0xffe59b) {
  const g = group(root, x, y, z)
  g.scale.setScalar(size)
  const brass = gold(),
    iron = 0x233047
  disk(g, iron, 0, 0.04, 0, 0.32, 0.095, 8)
  disk(g, brass, 0, 0.105, 0, 0.283, 0.068, 8)
  cyl(g, flat(warm), 0, 0.435, 0, 0.215, 0.188, 0.608, 8)
  for (let i = 0; i < 4; i++) {
    const a = (i * Math.PI) / 2 + Math.PI / 4
    tube(
      g,
      iron,
      [0.2 * Math.sin(a), 0.13, 0.2 * Math.cos(a)],
      [0.236 * Math.sin(a), 0.75, 0.236 * Math.cos(a)],
      0.022
    )
  }
  cyl(g, iron, 0, 0.79, 0, 0.078, 0.335, 0.182, 8)
  disk(g, brass, 0, 0.786, 0, 0.256, 0.019, 8)
  small(g, brass, 0, 0.92, 0, 0.069, 0.088, 0.069)
  halo(g, 0, 0.42, 0.1, warm, 1.28, 0.6)
  return g
}
export function shrub(root, x, y, z, r, seed, c = 0x49892c) {
  const rand = rng(seed),
    tint = new T.Color(c)
  small(root, tint.clone().multiplyScalar(0.66), x, y, z, r, r, r)
  for (let j = 0; j < 54; j++) {
    const a = TAU * j * 0.618,
      b = (2 * j + 1) / 54 - 1,
      d = Math.sqrt(1 - b * b)
    const v = tint.clone().multiplyScalar(0.37 + 0.64 * rand() + 0.48 * (b + 1))
    rock(
      root,
      v,
      x + d * Math.cos(a) * r * 0.88,
      y + b * r * 0.91,
      z + d * Math.sin(a) * r * 0.88,
      r * (0.12 + 0.18 * rand()),
      r * 0.207,
      r * 0.2
    )
  }
}
export function petalSpray(root, x, y, z, size, seed, tint = 0xffb4cc, count = 52) {
  const r = rng(seed)
  for (let j = 0; j < count; j++) {
    const a = r() * TAU,
      rad = Math.sqrt(r()) * size
    const col = new T.Color(tint).lerp(new T.Color(0xfffdf4), r() * 0.77)
    const petal = rock(
      root,
      col,
      x + Math.sin(a) * rad,
      y + r() * 0.009,
      z + Math.cos(a) * rad,
      0.065,
      0.013,
      0.038
    )
    petal.rotation.y = TAU * r()
  }
}
