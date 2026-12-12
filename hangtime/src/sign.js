import { T, V, group, mesh, cyl, oval, box, bar, flat, matte, canvasTexture } from './kit.js'
import { slab, shape, torus, seal, silver, metal, shade } from './detail.js'
import { BR, rng } from './sim.js'
import { volleyball } from './players.js'
import type from './letters.json'
import { shield, flashes, title, star, markings } from './crest.js'

const enamel = 0x081b3f

function cast(root, color, path, x, y, z, d, bevel = 0.67, n = 4) {
  const geo = new T.ExtrudeGeometry(path, {
    depth: d,
    bevelEnabled: !!bevel,
    bevelThickness: bevel,
    bevelSize: bevel,
    curveSegments: n,
    bevelSegments: 2,
    steps: 1
  })
  return mesh(root, geo, color, x, y, z)
}

// Individual Rubik outlines. Keep counters in letters such as 'a' and 'o'.
export function lettering(root, txt, c, x, y, z, width, height) {
  const shapes = []
  let pen = 0
  for (const ch of txt) {
    const [advance, paths] = type[ch],
      s = new T.ShapePath()
    for (const p of paths) {
      let i = 0
      const X = () => (pen + p[i++]) * 0.066,
        Y = () => p[i++] * 0.066
      s.moveTo(X(), Y())
      while (i < p.length) {
        if (p[i++] === 'L') s.lineTo(X(), Y())
        else s.quadraticCurveTo(X(), Y(), X(), Y())
      }
      s.currentPath.closePath()
    }
    if (paths.length) shapes.push(...s.toShapes())
    pen += advance + (/\d/.test(ch) ? 76 : -20)
  }
  const piece = cast(root, c, shapes, x, y, z, 3.45, 0.36, 3)
  const g = piece.geometry
  g.computeBoundingBox()
  const center = g.boundingBox.getCenter(V()),
    size = g.boundingBox.getSize(V())
  g.translate(-center.x, -center.y, 0)
  g.scale(width / size.x, height / size.y, 1)
  return piece
}
function robot(root, x, y) {
  const g = group(root, x, y, 0)
  const p = shape(53, 42, 9)
  for (const s of [-1, 1]) {
    const h = new T.Path()
    h.absarc(s * 10, 1.2, 6.2, 0, Math.PI * 2)
    p.holes.push(h)
    slab(g, enamel, s * 33, -1, 2.1, 7.7, 22, 6, 3.65, 1.3)
  }
  cast(g, enamel, p, 0, 0, 0, 5, 0.64, 6)
  cyl(g, enamel, 0, 27, 2.2, 2.6, 2.6, 16)
  oval(g, enamel, 0, 35.6, 2.2, 6.86, 6.86, 3.5)
}
function pair(root, x, y) {
  for (const s of [-1, 1]) {
    const p = new T.Shape()
    p.moveTo(-15, -26)
    p.lineTo(15, -26)
    p.lineTo(15, -18)
    p.bezierCurveTo(15, 4, -15, 4, -15, -18)
    p.closePath()
    cast(root, enamel, p, x + 17 * s, y, 0, 4.5, 0.71)
    oval(root, enamel, x + 17 * s, y + 14, 2.5, 11.76, 11.76, 3.6)
  }
}
function target(root, x, y) {
  const g = group(root, x, y, 0)
  for (const r of [15, 27]) {
    const rim = mesh(g, new T.RingGeometry(r - 3.45, r + 3.45, 48), enamel, 0, 0, 4)
    for (const outer of [-1, 1]) torus(g, enamel, 0, 0, 2.54, r + outer * 2, 2.21, false, 48)
    rim.castShadow = true
  }
  oval(g, enamel, 0, 0, 2.5, 5.8, 5.8, 3)
  bar(g, enamel, [0, 0, 4], [33, 33, 4], 2.8)
  const a = new T.Shape(
    [
      [17, 17],
      [17, 25],
      [28, 36],
      [28, 28],
      [36, 28],
      [25, 17]
    ].map(([x, y]) => new T.Vector2(x, y))
  )
  cast(g, enamel, a, 0, 0, 3, 3, 0.4)
}
function lacquer(part) {
  seal(part, true, true)
  for (const o of part.children) {
    if (o.material?.isMeshStandardMaterial && !o.material.map) {
      o.material.roughness = 0.387
      o.material.onBeforeCompile = (shader) => {
        shader.fragmentShader = shader.fragmentShader.replace(
          '#include <opaque_fragment>',
          `
          float edge=pow(1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.),3.);
          float reflection=pow(max(0.,dot(normal,normalize(vec3(-.43,.77,.56)))),18.);
          outgoingLight+=vec3(.33,.57,.84)*edge*.29+vec3(.33,.42,.55)*reflection;
          #include <opaque_fragment>`
        )
      }
    }
  }
  return part
}
function plate(root, j) {
  const g = group(root)
  const brass = silver()
  const housing = slab(g, 0x14274e, 0, 0, -30, 464, 120, 58, 33, 9.4)
  // A deep swept-back housing, with the buttons mounted on the front lip.
  housing.geometry.applyMatrix4(new T.Matrix4().makeShear(0, 0, 0, 0, 0.976, 0))
  slab(g, 0x21365a, 0, 0, -7.2, 462, 119, 11, 33, 3.9)
  slab(g, 0x051634, 0, 0, -4.2, 460, 118, 12, 32, 3.7)
  slab(g, j ? 0xe1914c : 0xfe7f0a, 0, -1, 1.5, 444, 101, 9, 25, 3)
  slab(g, j ? 0xfff5e4 : 0xffc301, 0, 0, 4.6, 443, 100, 10, 25, 4)
  for (const s of [-1, 1])
    for (const t of [-1, 1]) {
      const x = s * 199,
        y = t * 29
      oval(g, 0x633f2b, x, y - 1.55, 9.7, 8.62, 8.62, 2, 12)
      torus(g, brass, x, y, 10.6, 6.84, 1.52, false, 20)
      oval(g, brass, x, y, 11.33, 7.17, 7.17, 4.627, 20)
      const b = box(g, 0x48434b, x, y, 15.6, 7.6, 1.37, 0.95, 0.33)
      b.rotation.z = 0.36 * x + 0.2 * y
    }
  const art = group(g, 0, 0, 9.58)
  if (j === 0) robot(art, -119, -5)
  else if (j === 1) pair(art, -132, 0)
  else target(art, -111, -2)
  lettering(
    art,
    ['Play solo', 'Play a friend', 'Practice'][j],
    enamel,
    [41, 45, 41][j],
    j === 2 ? 0 : -2,
    0,
    [202, 263, 195][j],
    [46, 43, 38][j]
  )
  return lacquer(g)
}

// Cast letters, a separate painted rim and the miniature stitched ball.
function badge(base) {
  const g = group(base)
  const path = (points, dx = 0, dy = 0, s = 1) => {
    const p = new T.Shape()
    for (const [j, coords] of points.entries()) {
      const args = coords.map((v, i) => (i % 2 ? 162.5 - dy - v * s : dx + v * s - 282.5))
      if (!j) p.moveTo(...args)
      else if (args.length === 2) p.lineTo(...args)
      else if (args.length === 4) p.quadraticCurveTo(...args)
      else p.bezierCurveTo(...args)
    }
    p.closePath()
    return p
  }
  const plate = path(shield)
  const caseback = cast(g, 0x203960, plate, 0, -3, -36, 32, 6.85, 16)
  caseback.geometry.applyMatrix4(new T.Matrix4().makeShear(0, 0, 0, 0, 0.42, 0.11)).translate(-3, 0, 0)
  cast(g, 0x4e7096, plate, 0, 0, -5.5, 7.7, 3.24, 16)
  cast(g, 0x081c41, plate, 0, 0, -1.2, 6.35, 1.87, 16)
  for (const [color, points] of flashes) cast(g, color, path(points), 0, 0, 5.6, 5.2, 0.79, 10)
  for (const [flip, x, y, k] of markings) {
    cast(g, enamel, path(star, x, y, k * 1.18), 0, 0, -33, 37, 1.8, 6)
    cast(g, flip > 0 ? 0xffc300 : 0xffffff, path(star, x, y, k), 0, 0, 4, 6, 1.13, 6)
  }
  const medal = group(g, 80.5, 77.5, 4.5)
  const disk = cyl(medal, 0x061530, 0, 0, 0, 79.4, 79.4, 14, 72)
  disk.rotation.x = Math.PI / 2
  torus(medal, 0x203963, 0, 0, 3.5, 76, 3.52, false, 64)
  const mount = group(medal, 0, 1.5, 1)
  const ball = volleyball(mount)
  ball.rotation.set(0.62, -0.7, -0.37)
  mount.scale.set(69 / BR, 69 / BR, 26 / BR)
  const titleplate = group(g, 1, -41, 12.5)
  titleplate.rotation.z = 0.093
  for (const [word, paint, x, width] of title) {
    const letters = lettering(titleplate, word, paint, x, 0, 0, width, 106)
    letters.geometry.applyMatrix4(new T.Matrix4().makeShear(0, 0, 0.118, 0, 0, 0))
    letters.scale.z = 3.31
    const edge = mesh(titleplate, letters.geometry.clone(), 0x394464, x - 3.2, -4, -4)
    edge.scale.z = 3.47
  }
  return lacquer(g)
}

function lumber() {
  const rand = rng(93)
  const map = canvasTexture(256, 1024, (p, w, h) => {
    p.fillStyle = '#c88345'
    p.fillRect(0, 0, w, h)
    for (let j = 0; j < 340; j++) {
      const x = rand() * w
      p.beginPath()
      p.moveTo(x, 0)
      const even = j % 4
      p.strokeStyle = even ? 'rgba(69,26,9,' + (0.055 + rand() * 0.26) + ')' : '#ffd37896'
      p.lineWidth = rand() * 3 + 0.37
      for (let t = 1; t <= 32; t++)
        p.lineTo(
          x + Math.sin(t * 0.35 + x * 0.034) * 6 + Math.sin(x * 0.02 + t) * 2 + rand() * 0.96,
          (t * h) / 32
        )
      p.stroke()
    }
  })
  return matte(0xffffff, { map })
}
function legs(root) {
  const g = group(root),
    chrome = silver(),
    oak = lumber()
  const poles = []
  for (const s of [-1, 1]) {
    const x = s * 168
    const shoe = group(g, x, 0, 0)
    box(shoe, metal('steel'), 0, 3, 0, 114, 7, 88, 2)
    box(shoe, chrome, 0, 7, 0, 108, 5, 83, 1)
    box(shoe, metal('steel'), 0, 16, 0, 70, 16, 60, 3)
    box(shoe, chrome, 0, 24, 0, 70, 6, 61, 2)
    for (const t of [-1, 1])
      for (const j of [-1, 1]) {
        const z = j * 30,
          xx = t * 45
        cyl(shoe, chrome, xx, 11, z, 9, 8, 5, 14)
        cyl(shoe, chrome, xx, 15, z, 6, 6, 6, 6)
      }
    for (const j of [1, -1]) shade(shoe, 4, 0.8, 22 * j, 213, 108, 0.59)
    const pole = box(g, oak, x, 1, 0, 56, 1, 46)
    poles.push(pole)
    const bearing = group(g, x, 0, 0)
    for (const h of [0, 240]) {
      box(bearing, 0x44302d, 0, h, 16, 59, 27, 18, 3)
      oval(bearing, chrome, 0, h, 26, 9, 9, 4)
    }
    seal(shoe, true, true)
    seal(bearing, true, true)
    pole.castShadow = true
    pole.userData.collar = bearing
  }
  return (h) => {
    for (const p of poles) {
      p.scale.y = h - 22
      p.position.y = (22 + h) * 0.5
      p.userData.collar.position.y = h - 275
    }
  }
}

export function sign(root, buttons) {
  const g = group(root)
  const stand = group(g, -24, 0, -86)
  const stretch = legs(stand)
  const logo = badge(g)
  const items = buttons.map((el, j) => {
    const block = plate(g, j)
    const ring = slab(block, flat(0xffed67), 0, 0, -42, 481, 136, 8, 37, 3.35)
    ring.visible = false
    return { el, block, ring, spring: 0, dy: 0, base: 0 }
  })
  function layout(q, y, top, rows, phone = false) {
    // Local design units are scaled once by the projected width of a sign.
    g.scale.setScalar(q)
    const center = rows[1].x
    g.position.set(center, 0, 0)
    for (const [i, item] of items.entries()) {
      item.base = (y - rows[i].y) / q
      item.block.position.y = item.base
      item.block.rotation.set(0, 0.11, 0.018 + i * 0.004, 'YXZ')
    }
    logo.position.set((top.x - center) / q, (y - top.y) / q, -2)
    logo.scale.set(top.w / (565 * q), top.h / (325 * q), 1)
    logo.rotation.set(0, 0.058, 0.018, 'YXZ')
    stretch(phone ? items[0].base + 22 : logo.position.y + 50)
  }
  const canHover = matchMedia('(hover: hover)')
  return {
    group: g,
    layout,
    logo,
    stand,
    update(dt, t, motion, up) {
      g.visible = up
      if (!up) return
      for (const item of items) {
        const { el, block, ring } = item
        const focused = el.matches(':focus-visible') || el.matches('.pad :focus')
        const hot = focused || (canHover.matches && el.matches(':hover'))
        const goal = el.matches(':active') ? -12 : hot ? 22 : 0
        if (motion) {
          item.dy += ((goal - item.spring) * 330 - item.dy * 25) * Math.min(dt, 0.035)
          item.spring += item.dy * Math.min(dt, 0.035)
        } else item.spring = goal
        ring.visible = focused
        const u = item.spring / 23
        block.position.z = item.spring
        block.position.y = item.base + u * 2.75
        block.position.x = 7 * u
        block.rotation.y = 0.118 + u * 0.093
        block.scale.setScalar(1 + u * 0.036)
      }
    }
  }
}
