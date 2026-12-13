import { BR, clamp, side, gravity } from './sim.js'

const mix = (a, b, t) => a + (b - a) * t
const damp = (a, b, k, dt) => mix(a, b, 1 - Math.exp(-k * dt))
const ease = (t) => t * t * (3 - 2 * t)
const rad = Math.PI / 180

// Vertical framing in angle space. The top of the ball should stay clear
// of the scoreboard. Fit the player and ground marker in the same view.
function frame(c, s, ar, b, p) {
  const sn = Math.sin(c.yaw) * s,
    cs = Math.cos(c.yaw) * s
  const zBall = (c.x - b.x) * sn + (c.z - b.z) * cs,
    zFeet = (c.x - p.x) * sn + (c.z - p.z) * cs
  const xBall = (b.x - c.x) * cs - (b.z - c.z) * sn
  const elevation = Math.atan2(b.y - c.y, zBall)
  const angle = Math.asin(Math.min(0.99, BR / Math.hypot(zBall, c.y - b.y)))
  const low = Math.max(Math.atan2(c.y - p.y + 0.17, zFeet), angle - elevation)
  const high = elevation + angle
  const ceiling = ar < 0.94 ? 0.665 : 0.735,
    foot = 0.892
  let tan = Math.tan((c.fov * rad) / 2)
  // For an extreme near-side return the required field of view can grow.
  for (let i = 0; i < 2; i++) {
    const gap = high + low - Math.atan(tan * ceiling) - Math.atan(tan * foot)
    if (gap <= 0) break
    tan += (gap * (1 + tan * tan)) / (ceiling + foot)
  }
  const pitch = clamp(c.pitch, low - Math.atan(tan * foot), Math.atan(tan * ceiling) - high)
  const depth = zBall * Math.cos(pitch) + (c.y - b.y) * Math.sin(pitch)
  tan = Math.max(tan, (Math.abs(xBall) + BR) / (ar * 0.93 * Math.max(1, depth - BR * 0.46)))
  return { pitch, fov: Math.min(94, (Math.atan(tan) * 2) / rad) }
}

export function follow(cam, prev, g, local, dt, intro, yawInput = 0) {
  const s = side(local),
    p = g.players[local],
    b = g.ball
  const ar = cam.aspect,
    portrait = ar < 1
  const sep = Math.abs(b.x - p.x),
    base = portrait ? Math.max(10.45, 7.27 / ar) : 9.45
  const homeZ = s * p.z,
    behind = Math.max(0, s * b.z - homeZ)
  // Lead an upward hit so the tilt begins before the ball reaches its apex.
  const lead = clamp(b.vy / gravity(b.hits), 0, 0.32)
  const rise = b.y + lead * (b.vy - 0.5 * gravity(b.hits) * lead)
  const near = clamp((s * b.z + 4) / 6, 0, 1)
  const high = ease(clamp((rise - 4.2) / 4.08, 0, 1)) * (0.58 + 0.42 * near)
  const stretch = portrait ? Math.max(0, sep - 3) * 0.77 : Math.max(0, sep - 7) * 0.44
  const back = base + stretch + high * (portrait ? 0.12 : 0.98)
  const angle = yawInput
  const orbit = back + 1.2 + 0.83 * behind
  const x = p.x * 0.68 + b.x * 0.32 + s * Math.sin(angle) * orbit
  const z = s * (orbit * Math.cos(angle) + homeZ * 0.79 + 0.22)
  const height = portrait ? base * 0.75 : 7.08 + stretch * 0.35 + high * 0.53
  const pitch =
    Math.atan2(height - 1.92 - (portrait ? 0.63 : 1.26) * high, back + 4.1) - (portrait ? 0.012 : 0.041)
  const yaw = angle + Math.atan2(s * (p.x - b.x) * 0.18, back + 5)
  const fov = portrait
    ? Math.min(81, Math.max(67, (2 * Math.atan(0.343 / ar)) / rad))
    : Math.min(70, Math.max(58 + high * 3, (2 * Math.atan(0.888 / ar)) / rad))
  const c = prev || { x, z, y: height, pitch, yaw, fov }
  c.x = damp(c.x, x, 9.5, dt)
  c.y = damp(c.y, height, 5.2, dt)
  c.z = damp(c.z, z, 9.5, dt)
  c.pitch = damp(c.pitch, pitch, 6.8, dt)
  c.yaw = damp(c.yaw, yaw, 9.5, dt)
  c.fov = damp(c.fov, fov, 6.4, dt)
  // Ease into the framing needed for a high serve before the ball appears.
  // Blend the rendered view, not the tracking state, so the ramp runs at
  // the same speed at 30 and 120 Hz. Keep the full correction during play.
  const fit = ease(clamp((0.46 - b.delay) / 0.32, 0, 1))
  const safe = fit ? frame(c, s, ar, b, p) : c
  const viewPitch = mix(c.pitch, safe.pitch, fit)
  const viewFov = mix(c.fov, safe.fov, fit)
  if (fit === 1) {
    c.pitch = viewPitch
    c.fov = viewFov
  }
  // A high aerial pass over the selected neighbourhood. The last few metres
  // damp out before the countdown starts. The guest flies in from the other end.
  const u = clamp(intro, 0, 1),
    k = ease(u)
  const azimuth = 0.39 * k + 0.19 * Math.sin(u * Math.PI)
  const radius = 19.8 + 5 * k + (portrait ? 5 * k : 0)
  const heightAbove = Math.max(11.15, c.y + 1.15) + (portrait ? 44.5 : 33.2) * u ** 1.95
  const approachPitch = Math.atan2(heightAbove - 1.8, radius)
  cam.position.set(
    mix(c.x, s * Math.sin(azimuth) * radius, k),
    mix(c.y, heightAbove, k),
    mix(c.z, s * Math.cos(azimuth) * radius, k)
  )
  cam.rotation.order = 'YXZ'
  cam.rotation.set(
    -mix(viewPitch, approachPitch, k),
    (s < 0 ? Math.PI : 0) + mix(c.yaw, azimuth, k),
    -0.027 * Math.sin(Math.PI * u) ** 2
  )
  cam.fov = mix(viewFov, portrait ? 63 : 53, k)
  cam.updateProjectionMatrix()
  return c
}
