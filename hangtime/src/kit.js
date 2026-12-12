import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
export { T }
export const TAU = 2 * Math.PI
export const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z)
export function put(root, obj, x = 0, y = 0, z = 0) {
  root.add(obj)
  obj.position.set(x, y, z)
  return obj
}
export const group = (r, ...args) => put(r, new T.Group(), ...args)
export const matte = (color, params) => new T.MeshStandardMaterial({ color, roughness: 0.75, ...params })
export const flat = (color, params) => new T.MeshBasicMaterial({ color, ...params })
export function mesh(root, geom, color, x, y, z) {
  const obj = put(
    root,
    new T.Mesh(geom, color?.isMaterial || Array.isArray(color) ? color : matte(color)),
    x,
    y,
    z
  )
  obj.receiveShadow = true
  return obj
}
export function box(r, c, x, y, z, w, h, d, rad = 0) {
  return mesh(r, rad > 0 ? new RoundedBoxGeometry(w, h, d, 1, rad) : new T.BoxGeometry(w, h, d), c, x, y, z)
}
export function oval(r, c, x, y, z, a, b = a, d = a, seg = 20) {
  let o = mesh(r, new T.SphereGeometry(1, seg, Math.ceil(seg * 0.7)), c, x, y, z)
  o.scale.set(a, b, d)
  return o
}
export function cyl(r, c, x, y, z, a, b, h, n = 20) {
  return mesh(r, new T.CylinderGeometry(a, b, h, n), c, x, y, z)
}
export function bar(r, c, p, q, rad, b = rad, seg = 10) {
  let a = V(...p),
    d = V(...q),
    e = d.clone().sub(a)
  let m = cyl(r, c, ...a.add(d).multiplyScalar(0.5).toArray(), b, rad, e.length(), seg)
  m.quaternion.setFromUnitVectors(V(0, 1, 0), e.normalize())
  return m
}
export function pipe(r, c, pts, rad, steps = 14, sides = 8) {
  const curve = new T.CatmullRomCurve3(pts.map((p) => V(...p)))
  return mesh(r, new T.TubeGeometry(curve, steps, rad, sides, false), c)
}
export function tri(r, c, p, q, t) {
  const g = new T.BufferGeometry()
  g.setAttribute('position', new T.Float32BufferAttribute([...p, ...q, ...t, ...p, ...t, ...q], 3))
  g.computeVertexNormals()
  return mesh(r, g, c)
}
export function canvasTexture(w, h, paint) {
  const cv = document.createElement('canvas')
  cv.width = w
  cv.height = h
  paint(cv.getContext('2d'), w, h)
  const tex = new T.CanvasTexture(cv)
  tex.colorSpace = T.SRGBColorSpace
  tex.anisotropy = 4
  return tex
}
// Batch stationary opaque parts in local space. Keep dynamic joints and
// textured materials separate to make each environment cheap to draw.
export function fuse(root, { cast = false, receive = true } = {}) {
  root.updateWorldMatrix(true, true)
  const inv = root.matrixWorld.clone().invert(),
    all = [],
    rm = []
  root.traverse((o) => {
    if (
      !o.isMesh ||
      !o.material.isMeshStandardMaterial ||
      o.material.map ||
      o.material.transparent ||
      o.material.emissive.getHex() ||
      o.material.vertexColors
    )
      return
    let g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone()
    g.applyMatrix4(inv.clone().multiply(o.matrixWorld))
    for (const k of Object.keys(g.attributes)) if (!['position', 'normal'].includes(k)) g.deleteAttribute(k)
    const count = g.attributes.position.count,
      c = o.material.color,
      colors = new Float32Array(count * 3)
    for (let j = 0; j < count; j++) c.toArray(colors, j * 3)
    g.setAttribute('color', new T.BufferAttribute(colors, 3))
    all.push(g)
    rm.push(o)
  })
  if (!rm.length) return
  for (const o of rm) {
    o.removeFromParent()
    o.geometry.dispose()
    o.material.dispose()
  }
  const geo = mergeGeometries(all)
  const m = mesh(root, geo, matte(0xffffff, { vertexColors: true }))
  m.castShadow = cast
  m.receiveShadow = receive
  for (const g of all) g.dispose()
  return m
}
export function dispose(root) {
  root.removeFromParent()
  const resources = new Set()
  root.traverse((o) => {
    if (o.geometry) resources.add(o.geometry)
    if (o.material) {
      if (!o.material.userData.shared) resources.add(o.material)
      if (o.material.map && !o.material.map.userData.shared) resources.add(o.material.map)
    }
  })
  for (const res of resources) res.dispose()
}
export function blob(r, size, alpha, segments = 1) {
  const tex = canvasTexture(128, 128, (c) => {
    const grad = c.createRadialGradient(64, 64, 0, 64, 64, 64)
    grad.addColorStop(0, 'rgba(9,18,52,1)')
    grad.addColorStop(0.5, 'rgba(9,18,52,.6)')
    grad.addColorStop(1, 'rgba(9,18,52,0)')
    c.fillStyle = grad
    c.fillRect(0, 0, 128, 128)
  })
  const m = mesh(
    r,
    new T.PlaneGeometry(size, size, segments, segments),
    flat(0xffffff, { map: tex, transparent: true, opacity: alpha, depthWrite: false })
  )
  m.rotation.x = -Math.PI / 2
  return m
}
