import { views, poseFor } from './viewpoints.js'
import { roofline } from './clearance.js'
import { clamp } from './sim.js'

const limit = (p) => {
  p.radius = clamp(p.radius, 11, 68)
  p.tilt = clamp(p.tilt, 0.31, 1.53)
  const s = Math.max(1, Math.hypot(p.x, p.z) / 74)
  p.x /= s
  p.z /= s
}
const ease = (t) => t * t * (3 - 2 * t)
const mix = (a, b, t) => a + (b - a) * t
const shortest = (a) => Math.atan2(Math.sin(a), Math.cos(a))

// A separate camera controller for the public tour. No interaction here changes
// any simulation state. The CPU rally continues even with the UI out of view.
export class Explorer {
  constructor(canvas) {
    this.points = new Map()
    this.venue = 0
    this.reset()
    this.active = false
    this.blend = 0
    const on = (evt, f) => canvas.addEventListener(evt, f, { passive: false })
    const spacing = () => {
      const [a, b] = this.points.values()
      return Math.max(1, Math.hypot(b.x - a.x, b.y - a.y))
    }
    on('contextmenu', (e) => {
      if (this.active) e.preventDefault()
    })
    on('pointerdown', (e) => {
      if (!this.active || this.locked) return
      e.preventDefault()
      canvas.setPointerCapture(e.pointerId)
      this.points.set(e.pointerId, {
        x: e.clientX,
        y: e.clientY,
        pan: e.button !== 0 || e.shiftKey,
        travel: 0
      })
      this.takeOver(true)
      if (this.points.size > 1) for (const p of this.points.values()) p.pan = true
    })
    on('pointermove', (e) => {
      const p = this.points.get(e.pointerId)
      if (!p || this.locked) return
      const dx = e.clientX - p.x,
        dy = e.clientY - p.y
      const pinch = this.points.size === 2
      const gap = pinch ? spacing() : 0
      p.x = e.clientX
      p.y = e.clientY
      p.travel += Math.hypot(dx, dy)
      if (p.travel >= 3) this.custom = true
      const h = Math.min(innerHeight, innerWidth * 1.23)
      if (pinch) {
        this.goal.radius *= gap / spacing()
        this.pan((dx * 0.55) / h, (dy * 0.55) / h)
      } else if (p.pan || e.shiftKey) this.pan(dx / h, dy / h)
      else {
        this.goal.a -= (4.2 * dx) / h
        this.goal.tilt += (2.28 * dy) / h
      }
      limit(this.goal)
    })
    on('pointerup', (e) => {
      const p = this.points.get(e.pointerId)
      if (p && !p.pan && p.travel < 6 && this.clean) this.hide(false)
      this.points.delete(e.pointerId)
    })
    for (const evt of ['pointercancel', 'lostpointercapture']) on(evt, (e) => this.points.delete(e.pointerId))
    on('wheel', (e) => {
      if (!this.active || this.locked) return
      e.preventDefault()
      const factor = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 180 : 1
      this.takeOver(true)
      this.goal.radius *= Math.exp(clamp(e.deltaY * factor * 0.00167, -0.4, 0.4))
      limit(this.goal)
    })
    window.addEventListener('blur', () => this.points.clear())
  }
  takeOver(zoom = false) {
    if (this.route) {
      this.goal = { ...this.pos }
      this.route = null
    }
    this.moving = false
    if (!zoom) this.custom = true
  }
  jump(direction) {
    const n = views[this.venue].length + 1
    this.stop = (this.stop + direction + n) % n
    const { name, pose } = poseFor(this.venue, this.stop)
    const d = Math.hypot(pose.x - this.pos.x, pose.z - this.pos.z)
    pose.a = this.pos.a + shortest(pose.a - this.pos.a)
    this.goal = pose
    this.moving = false
    this.custom = false
    this.points.clear()
    this.route = {
      start: { ...this.pos },
      time: 0,
      span: 0.877 + Math.min(0.993, d * 0.018),
      gain: Math.min(15, d * 0.218)
    }
    this.stopName = name
  }
  reset(id = this.venue) {
    this.stop = 0
    this.venue = id
    this.custom = false
    this.route = null
    this.heightField = null
    const { pose, name } = poseFor(id, 0)
    this.stopName = name
    this.goal = pose
    this.pos = { ...this.goal }
    this.moving = true
    this.revolutions = undefined
    this.points.clear()
  }
  pan(dx, dy) {
    const p = this.goal,
      c = Math.cos(p.a),
      s = Math.sin(p.a),
      d = p.radius * 1.09
    p.x -= (dx * c + dy * s) * d
    p.z -= (dy * c - dx * s) * d
  }
  hide(clean) {
    this.clean = clean
    document.body.classList.toggle('clean', clean)
    document.getElementById('tour').inert = clean
  }
  set(active, clear = false) {
    this.hide(false)
    this.points.clear()
    if (active && !this.active) this.reset()
    this.active = active
    if (clear) this.blend = 0
    this.revolutions = undefined
    document.body.classList.toggle('exploring', active)
    document.getElementById('viewLabel').textContent = active ? 'Watch rally' : 'Explore'
  }
  update(dt, input, motion) {
    const step = dt * 1.21
    this.blend = motion ? clamp(this.blend + (this.active ? step : -step), 0, 1) : Number(this.active)
    if (!this.active) return
    const down = (k) => +input.keys.has(k)
    const pad = input.look
    const yaw = down('ArrowLeft') - down('ArrowRight') - pad.x
    const tilt = down('ArrowUp') - down('ArrowDown') - pad.y
    const lateral = down('KeyA') - down('KeyD') - input.panX
    const forward = down('KeyW') - down('KeyS') - input.panY
    const zoom = down('KeyQ') - down('KeyE') + down('Minus') - down('Equal') + pad.zoom
    if (yaw || tilt || lateral || forward || zoom) this.takeOver(!yaw && !tilt && !lateral && !forward)
    if (this.route) {
      const r = this.route
      r.time += dt
      const f = motion ? ease(Math.min(1, r.time / r.span)) : 1
      for (const k of Object.keys(this.goal)) this.pos[k] = mix(r.start[k], this.goal[k], f)
      this.pos.radius += Math.sin(f * Math.PI) * r.gain
      this.pos.tilt += Math.sin(f * Math.PI) * Math.min(0.271, r.gain * 0.021)
      if (f === 1) {
        this.route = null
        this.moving = this.stop === 0
      }
      return
    }
    this.pan(lateral * dt * 0.57, forward * dt * 0.57)
    const p = this.goal
    p.a += dt * (this.moving && motion ? 0.084 : yaw * 1.57)
    p.tilt += dt * tilt * 0.92
    p.radius *= Math.exp(zoom * dt * 1.32)
    limit(p)
    if (this.custom && this.heightField) p.target = Math.max(1.92, this.heightField(p.x, p.z) * 0.599)
    for (const k of Object.keys(p)) this.pos[k] = mix(this.pos[k], p[k], motion ? 1 - Math.exp(-dt * 13) : 1)
  }
  apply(c, map, id) {
    if (!this.blend) return
    const p = this.pos,
      k = ease(this.blend)
    const roof = map ? (map.clearance ||= roofline(map.neighborhood, id)) : () => 0
    this.heightField = roof
    const v = c.position
    // Expand the vertical lens first, then back away only as far as needed
    // to preserve the useful width around a named subject on a phone.
    const narrow = clamp((1 - c.aspect) / 0.44, 0, 1)
    const lens = mix(56, 71, narrow)
    const halfWidth = Math.tan((lens * Math.PI) / 360) * c.aspect
    const dist = p.radius * clamp(0.51 / halfWidth, 1, 2.32)
    const y = dist * Math.sin(p.tilt),
      z = dist * Math.cos(p.tilt)
    // Interpolate in polar coordinates. Even if the camera is on the
    // far side, returning to play arcs around the court.
    const angle = Math.atan2(v.x, v.z)
    // Keep a single winding number for the full transition. As the CPU
    // runs past the centre line the shortest route can change sides.
    if (k === 1) this.revolutions = undefined
    else if (this.revolutions === undefined) this.revolutions = Math.round((p.a - angle) / (Math.PI * 2))
    const b = angle + (p.a - angle - (this.revolutions || 0) * Math.PI * 2) * k
    const yaw = b + shortest(c.rotation.y - angle) * (1 - k)
    const r = mix(Math.hypot(v.x, v.z), z, k)
    const x = p.x * k + r * Math.sin(b),
      depth = p.z * k + r * Math.cos(b)
    // Lift the pivot above the inspected building. The eye also clears
    // any separate high roof on the outside of the orbit.
    const subject = roof(p.x, p.z)
    const auto = Math.max(1.92, subject * 0.599)
    const center = p.target ?? auto
    const clearance = roof(x, depth) + 1.83
    const altitude = Math.max(center + Math.max(y, 5.01), subject + dist * 0.17, clearance)
    const eye = Math.max(mix(v.y, altitude, k), Math.min(1, k * 6) * clearance)
    v.set(x, eye, depth)
    const pitch = -Math.atan2(altitude - center, z)
    c.rotation.set(mix(c.rotation.x, pitch, k), yaw, c.rotation.z * (1 - k), 'YXZ')
    c.fov = mix(c.fov, lens, k)
    c.updateProjectionMatrix()
  }
}
