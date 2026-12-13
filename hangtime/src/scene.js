import { T, TAU, group, mesh, flat, dispose, blob } from './kit.js'
import { BR, clamp, floorAt, side } from './sim.js'
import { courts, createCourt } from './court.js'
import { buildPlace } from './places.js'
import { lobby } from './lobby.js'
import { athlete, volleyball } from './players.js'
import { skin } from './roster.js'

import { follow } from './camera.js'
const $ = (s) => document.querySelector(s)
function marker(root) {
  const o = group(root)
  function ring(r, a, color, y = 0) {
    const m = mesh(
      o,
      new T.RingGeometry(r - a, r, 64),
      flat(color, { transparent: true, opacity: 1, depthWrite: false }),
      0,
      y,
      0
    )
    m.rotation.x = -Math.PI / 2
    return m
  }
  const rim = ring(0.88, 0.17, 0x002751),
    white = ring(0.843, 0.095, 0xffffff, 0.004),
    core = ring(0.346, 0.08, 0xffffff, 0.008)
  rim.material.opacity = 0.65
  const shadow = blob(o, 1.95, 0.53, 12)
  shadow.position.y = -0.014
  const meshes = [rim, white, core, shadow]
  // A single tangent plane cuts through the court at the lip of the ramp.
  // Drape the geometry over it so the outer ring stays whole at every height.
  return (b, t, local) => {
    const f = floorAt(b.x, b.z),
      high = clamp((b.y - f - BR) / 6, 0, 1)
    o.position.set(b.x, 0.037, b.z)
    shadow.material.opacity = 0.56 - 0.35 * high
    const pulse = b.delay > 0 ? 1 + 0.07 * Math.sin(10 * t) : 1
    for (const m of meshes) {
      const scale = m === shadow ? 1 + 0.7 * high : m === core ? pulse * (0.42 + high) : pulse
      m.scale.set(scale, scale, 1)
      const v = m.geometry.attributes.position
      for (let j = 0; j < v.count; j++) {
        v.setZ(j, floorAt(b.x + scale * v.getX(j), b.z - scale * v.getY(j)))
      }
      v.needsUpdate = true
    }
    white.material.color.set(b.hits > 4 && side(local) * b.z > 0 ? 0xffdc37 : 0xffffff)
  }
}
// This small chevron reflects the physical aim immediately. The body
// eases into a turn over several frames while a jump or dive is in progress.
function heading(root) {
  const arrows = []
  for (const [color, scale] of [
    [0x062747, 1.32],
    [0xffdc31, 1]
  ]) {
    const geo = new T.BufferGeometry()
    geo.setAttribute('position', new T.Float32BufferAttribute(new Float32Array(12), 3))
    geo.setIndex([0, 1, 2, 0, 2, 3])
    const arrow = mesh(root, geo, flat(color, { side: T.DoubleSide }))
    arrow.frustumCulled = false
    arrows.push({ arrow, scale })
  }
  return (p, visible) => {
    for (const { arrow, scale } of arrows) {
      arrow.visible = visible
      if (!visible) continue
      const v = arrow.geometry.attributes.position
      let i = 0
      for (const [r, q] of [
        [0, 0.212],
        [0.236, -0.146],
        [0, -0.061],
        [-0.236, -0.146]
      ]) {
        const x = p.x + (q * scale + 0.775) * p.fx + r * scale * p.fz,
          z = p.z + (q * scale + 0.775) * p.fz - r * scale * p.fx
        v.setXYZ(i++, x, floorAt(x, z) + (scale > 1 ? 0.065 : 0.078), z)
      }
      v.needsUpdate = true
    }
  }
}
function particles(root) {
  const n = 150
  const geo = new T.BoxGeometry(0.063, 0.153, 0.031)
  const m = new T.InstancedMesh(geo, flat(0xffffff), n)
  m.frustumCulled = false
  m.count = 0
  root.add(m)
  const item = new T.Object3D(),
    color = new T.Color()
  const bits = []
  function fire(b, k, type) {
    const big = type === 'point' || type === 'end'
    const palette = big
      ? [0xffcd16, 0x00ffcd, 0xff433d, 0xffeffd, 0x0141ce]
      : type === 'smash'
        ? [0xffc506, 0xff631a, 0xffffff]
        : [0xfffbec, 0xbffffa]
    const count = big ? 65 : type === 'land' ? 6 : 15
    const force = big ? 6 : type === 'land' ? 1.5 : 3.7
    for (let i = 0; i < count; i++) {
      const a = Math.random() * TAU,
        v = force * (0.27 + Math.random())
      bits.push({
        x: b.x + 0.25 * Math.cos(a),
        y: b.y + 0.14,
        z: b.z + 0.25 * Math.sin(a),
        vx: Math.cos(a) * v,
        vy: force * (Math.random() + 0.5),
        vz: v * Math.sin(a),
        life: big ? 1.15 : 0.32,
        age: 0,
        c: palette[i % palette.length],
        big
      })
    }
    if (bits.length > n) bits.splice(0, bits.length - n)
  }
  function update(dt) {
    m.count = 0
    for (let k = bits.length - 1; k >= 0; k--) {
      const p = bits[k]
      p.age += dt
      if (p.age >= p.life) {
        bits.splice(k, 1)
        continue
      }
      p.vy -= dt * 12
      p.y += p.vy * dt
      p.x += p.vx * dt
      p.z += p.vz * dt
      const f = 1 - p.age / p.life
      item.position.set(p.x, p.y, p.z)
      item.rotation.set(p.age * 5, k + p.age * 6, k + p.age * 7)
      item.scale.setScalar((p.big ? 1.62 : 1.38) * Math.sqrt(f))
      item.updateMatrix()
      m.setMatrixAt(m.count, item.matrix)
      m.setColorAt(m.count++, color.set(p.c))
    }
    if (m.count) {
      m.instanceMatrix.needsUpdate = true
      m.instanceColor.needsUpdate = true
    }
  }
  return {
    update,
    fire,
    clear() {
      bits.length = 0
    }
  }
}
export class Stage {
  constructor(canvas, prefs, initialCourt = prefs.court) {
    this.prefs = prefs
    const renderer = (this.renderer = new T.WebGLRenderer({
      canvas,
      alpha: false,
      antialias: true,
      powerPreference: 'high-performance'
    }))
    renderer.autoClear = false
    renderer.shadowMap.type = T.PCFSoftShadowMap
    this.main = new T.Scene()
    this.cam = new T.PerspectiveCamera(52, 1, 0.075, 320)
    this.portraits = new Map()
    this.lobby = lobby(this.main, this.cam, prefs)
    this.actors = group(this.main)
    this.players = []
    this.jobs = new Map()
    this.target = marker(this.actors)
    this.aim = heading(this.actors)
    this.ball = volleyball(this.actors)
    this.spin = group(this.actors)
    for (let k = 0; k < 2; k++) {
      mesh(
        this.spin,
        new T.TorusGeometry(BR + 0.145 + k * 0.06, 0.018, 6, 48, 3.93),
        flat(0xfffabe, { transparent: true, opacity: 0.74 }),
        0,
        k * 0.15,
        0
      ).rotation.set(1.45, 0.1, k * 3.14)
    }
    this.vfx = particles(this.actors)
    this.power = 0
    this.t = 0
    this.autoRes = 1.55
    this.size()
    this.load(initialCourt)
    this.reset()
  }
  size() {
    const w = innerWidth,
      h = innerHeight,
      { renderer: r, prefs: p } = this
    this.w = w
    this.h = h
    if (this.cam.aspect !== w / h) this.tracking = null
    this.cam.aspect = w / h
    const max = p.quality === 0 ? 1 : p.quality === 2 ? 2 : this.autoRes
    r.setPixelRatio(Math.min(devicePixelRatio, max, Math.sqrt(3600000 / (w * h))))
    r.setSize(w, h, false)
    r.shadowMap.enabled = p.quality !== 0 && !(p.quality === 1 && this.autoRes <= 0.75)
    r.shadowMap.needsUpdate = true
  }
  reset({ keepCamera = false } = {}) {
    this.renderer.shadowMap.needsUpdate = true
    this.vfx.clear()
    if (!keepCamera) this.tracking = null
    this.power = 0
    this.pointAt = null
  }
  load(id) {
    if (this.id === id) return
    if (this.map) {
      this.map.sun.shadow.dispose()
      this.map.dispose()
      dispose(this.map.env)
    }
    this.renderer.shadowMap.needsUpdate = true
    this.id = id
    const c = courts[id]
    this.map = createCourt(this.main, c)
    this.scenery = group(this.map.env)
    this.place = buildPlace(this.scenery, c, this.map.world)
    this.map.world.end()
    this.scenery.traverse((obj) => {
      if (obj.isMesh && (!obj.material.transparent || obj.material.map)) obj.layers.enable(5)
    })
    this.map.env.traverse((obj) => {
      if (obj.isLight) obj.layers.enable(5)
    })
  }
  effect(type, i, b, g) {
    const p = g.players[i]
    if (type === 'point') this.pointAt = { ...b }
    if (this.prefs.motion && ['hit', 'smash', 'point', 'land', 'jump'].includes(type))
      this.vfx.fire(type === 'land' || type === 'jump' ? p : b || g.ball, i, type)
    if (['point', 'hit', 'smash', 'net'].includes(type)) this.power = 1
  }
  lobbyCam(dt) {
    this.lobby.update(this.t, dt, this.w, this.h, this.id, this.prefs.motion)
  }
  follow(g, local, dt, intro) {
    this.tracking = follow(this.cam, this.tracking, g, local, dt, intro, this.turn || 0)
    this.explorer?.apply(this.cam, this.map, this.id)
  }
  lineup(styles) {
    for (const [i, p] of styles.entries()) {
      const current = this.players[i]
      if (current?.style.key === skin(p).key) continue
      const next = athlete(this.actors, i, p)
      if (current) dispose(current.model)
      this.players[i] = next
    }
  }
  preview(target, look) {
    if (target) this.jobs.set(target, look)
  }
  portrait(target, look) {
    const style = skin(look),
      n = style.key
    const r = this.renderer,
      ctx = target.getContext('2d')
    if (target.dataset.appearance === String(n)) return
    target.dataset.appearance = String(n)
    if (this.portraits.has(n)) {
      ctx.drawImage(this.portraits.get(n), 0, 0)
      return
    }
    if (!this.badge) {
      const scene = new T.Scene()
      const cam = new T.OrthographicCamera(-0.672, 0.672, 0.683, -0.661, 0.1, 20)
      cam.position.set(0, 1.047, 4)
      const sun = new T.DirectionalLight(0xffedd4, 2.5)
      sun.position.set(-1.75, 2, 2)
      scene.add(sun, new T.HemisphereLight(0xfffffe, 0xffbcac, 1.66))
      this.badge = { cam, scene }
    }
    const { scene, cam } = this.badge
    const avatar = athlete(scene, 1, look)
    avatar.shadow.visible = false
    scene.background = new T.Color(style.ground)
    avatar.anchor.rotation.y = -0.265
    avatar.anchor.rotation.z = 0.04
    const d = target.width / r.getPixelRatio()
    r.setViewport(0, 0, d, d)
    r.setScissor(0, 0, d, d)
    r.setScissorTest(true)
    r.clear()
    r.render(scene, cam)
    ctx.drawImage(
      r.domElement,
      0,
      r.domElement.height - target.height,
      target.width,
      target.height,
      0,
      0,
      target.width,
      target.height
    )
    r.setScissorTest(false)
    r.setViewport(0, 0, this.w, this.h)
    const copy = document.createElement('canvas')
    copy.width = target.width
    copy.height = target.height
    copy.getContext('2d').drawImage(target, 0, 0)
    dispose(avatar.model)
    if (this.portraits.size >= 12) this.portraits.delete(this.portraits.keys().next().value)
    this.portraits.set(n, copy)
  }
  draw(dt, g, local, intro, fft, trip) {
    if (this.w !== innerWidth || this.h !== innerHeight) this.size()
    if (trip && !trip.state.world) {
      trip.finishDraw(this.renderer, this.cam.aspect)
      return
    }
    for (const [target, p] of this.jobs) {
      if (target.isConnected) this.portrait(target, p)
    }
    this.jobs.clear()
    const r = this.renderer,
      t = (this.t += dt)
    this.power = Math.max(0, this.power - dt * 1.72)
    r.shadowMap.autoUpdate = true
    if (this.lobby) {
      this.lobby.rig.visible = !g
      this.map.platform.visible = !!g
    }
    this.actors.visible = !!g
    this.scenery.rotation.y = local ? Math.PI : 0
    // On narrow screens the spectator islands tuck around the far corners,
    // preserving the playing surface, sight lines and fixed simulation bounds.
    const poster = [0, 0.031, 0, 0, 0.452, 0.611, 0][this.id]
    // Restore the authored positions while orbiting. Viewpoint targets
    // stay in world coordinates, including on a portrait screen.
    const portrait = g
      ? clamp((1.176 - this.cam.aspect) / 0.579, 0, 1) * (1 - (this.explorer?.blend || 0))
      : clamp(poster + (1.778 - this.cam.aspect) * 0.569, 0, 1)
    this.map.sky(this.cam, this.prefs.motion ? t : 0)
    this.place(this.prefs.motion ? t : 0, this.power, fft, g, local, portrait)
    if (g) {
      const b = g.ball
      for (let i = 0; i < 2; i++) {
        const f = this.players[i]
        const win = g.finished && g.score[i] > g.score[1 - i]
        const p = g.players[i]
        if ((this.cpu || this.tour) && i === 1 && b.z > 0 && Math.hypot(p.vx, p.vz) < 0.31 && !p.air) {
          const a = Math.atan2(b.x - p.x, b.z - p.z)
          f.pose({ ...p, fx: Math.sin(a), fz: Math.cos(a) }, t, win, dt)
        } else f.pose(p, t, win, dt)
      }
      this.map.net(b, t)
      // Wind the ball into place on the serve clock. It settles at the
      // exact simulation radius and orientation before gravity takes over.
      const arrival = 1 - clamp(b.delay / 0.32, 0, 1)
      const grow = T.MathUtils.smoothstep(arrival, 0, 0.69)
      const settle = T.MathUtils.smoothstep(arrival, 0.69, 1)
      const scale = this.prefs.motion ? grow + 0.09 * (grow - settle) : 1
      const twist = this.prefs.motion ? (1 - arrival) ** 2 * 1.64 : 0
      this.ball.position.set(b.x, b.y, b.z)
      this.ball.scale.setScalar(scale)
      this.ball.rotation.set(b.spin - twist, -0.35 * b.spin, 0.4 * b.spin + 0.33)
      this.ball.visible = arrival > 0 && !g.finished
      this.spin.visible = this.ball.visible && b.smash > 0.07
      this.spin.position.copy(this.ball.position)
      this.spin.rotation.set(0.43, 6 * t, -0.36)
      this.target(b, t, local)
      this.aim(g.players[local], !g.finished && !intro && !this.tour)
      this.vfx.update(dt)
      this.follow(g, local, dt, this.prefs.motion ? intro : 0)
      // During a close look at a landmark the ongoing rally can carry the
      // ball right through the lens. Clear it gently for that camera only.
      const e = this.explorer
      const inspecting = this.tour && e?.blend > 0.35 && Math.hypot(e.pos.x, e.pos.z) > 6
      const fade = inspecting
        ? T.MathUtils.smoothstep(e.blend, 0.35, 0.94) *
          (1 - T.MathUtils.smoothstep(this.cam.position.distanceTo(this.ball.position), 6.2, 12.3))
        : this.prefs.motion
          ? 0
          : 1 - grow
      const [shell, lining] = this.ball.children
      shell.material.transparent = fade > 0
      shell.material.opacity = 1 - fade
      lining.visible = fade === 0
      if (fade > 0.997) this.ball.visible = this.spin.visible = false
      for (const ring of this.spin.children) ring.material.opacity = 0.74 * (1 - fade)
    } else this.lobbyCam(dt)
    trip?.camera(this.cam, !g)
    this.map.prepass(r, this.main, this.cam, r.shadowMap.enabled || this.prefs.quality === 2, local)
    r.clear()
    r.render(this.main, this.cam)
    trip?.finishDraw(r, this.cam.aspect)
  }
}
