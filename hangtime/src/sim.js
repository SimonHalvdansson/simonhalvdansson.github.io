// Fixed-step game rules. World axes: Y up, +Z on the first player's side.
// No DOM or wall clock. Same integrator for the match, trajectory search and training.
export const DT = 1 / 120,
  W = 6.7,
  L = 8.6,
  BR = 1.17,
  NET = 1.94,
  SPEED = 6.2,
  EDGE = 1.55
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
export const side = (i) => (i === 0 ? 1 : -1)
export const empty = () => ({ x: 0, z: 0, jump: false, dive: false })
export function floorAt(x, z) {
  const qx = Math.max(0, Math.abs(x) - W + EDGE),
    qz = Math.max(0, Math.abs(z) - L + EDGE)
  return 0.34 * Math.hypot(qx, qz)
}
export function rng(seed) {
  let x = seed | 0
  return () => {
    x = (Math.imul(1664525, x) + 1013904223) | 0
    return (x >>> 0) / 4294967296
  }
}
function player(i) {
  return {
    x: 0,
    y: 0,
    z: 6.48 * side(i),
    vx: 0,
    vy: 0,
    vz: 0,
    fx: 0,
    fz: -side(i),
    air: false,
    dive: 0,
    recover: 0,
    buffer: 0,
    lock: 0,
    stride: 0,
    impact: 0,
    squash: 0
  }
}
export function ball(i, x = 0, z = 4.65, delay = 1.63) {
  return {
    x,
    y: 8.3,
    z: z * side(i),
    vx: 0,
    vy: 0,
    vz: 0,
    delay,
    hits: 0,
    last: -1,
    chain: 0,
    spin: 0,
    smash: 0,
    net: 0
  }
}
export function createGame({ duration = 100, server = 0, practice = false, countdown = 2.8 } = {}) {
  return {
    players: [player(0), player(1)],
    ball: ball(server),
    score: [0, 0],
    time: duration,
    duration,
    practice,
    server,
    ot: false,
    countdown,
    tick: 0,
    finished: false,
    point: 0,
    best: 0,
    stats: [
      { hits: 0, dives: 0, aces: 0 },
      { hits: 0, dives: 0, aces: 0 }
    ],
    rallies: 0
  }
}
export function move(p, i, input, dt = DT) {
  const s = side(i)
  p.lock = Math.max(0, p.lock - dt)
  p.impact = Math.max(0, p.impact - dt)
  p.squash = Math.max(0, p.squash - dt)
  p.buffer = input.jump ? 0.135 : Math.max(0, p.buffer - dt)
  const len = Math.hypot(input.x, input.z)
  const dx = input.x / Math.max(1, len),
    dz = input.z / Math.max(1, len)
  const free = p.recover <= 0 && p.dive <= 0
  if (free && len > 0.075) {
    p.fx = input.x / len
    p.fz = input.z / len
  }
  if (free && p.buffer > 0 && !p.air) {
    p.vy = 7.75
    p.air = true
    p.buffer = 0
  }
  if (free && input.dive) {
    p.vx = p.fx * 9.6
    p.vz = p.fz * 9.6
    p.dive = 0.46
    p.vy = p.air ? Math.min(3.1, Math.max(0.25, p.vy * 0.44)) : 3.9
    p.air = true
    p.buffer = 0
  }
  if (p.dive > 0) {
    p.dive = Math.max(0.001, p.dive - dt)
    const drag = Math.exp(-1.32 * dt)
    p.vx *= drag
    p.vz *= drag
  } else if (p.recover > 0) {
    p.recover = Math.max(0, p.recover - dt)
    const drag = Math.exp(-13 * dt)
    p.vx *= drag
    p.vz *= drag
  } else {
    const response = 1 - Math.exp(-(p.air ? 8 : 23) * dt)
    p.vx += (dx * SPEED - p.vx) * response
    p.vz += (dz * SPEED - p.vz) * response
  }
  p.x = clamp(p.x + p.vx * dt, -W + 0.38, W - 0.38)
  p.z = s * clamp(s * (p.z + p.vz * dt), 0.4, L - 0.38)
  const f = floorAt(p.x, p.z)
  if (p.air) {
    p.vy -= 24 * dt
    p.y += p.vy * dt
    if (p.y <= f && p.vy <= 0) {
      p.air = false
      p.squash = 0.13
      p.vy = 0
      if (p.dive > 0) {
        p.dive = 0
        p.recover = 0.31
      }
    }
  }
  if (!p.air) {
    p.y = f
    p.stride += Math.hypot(p.vx, p.vz) * dt * 2.45
  }
}
// A separate time scale for free flight. Both axes get the same slowdown and
// gravity scales quadratically, so an aimed set still travels the same distance.
// Player input, the match clock, jump windows and recovery stay at full speed.
export const BALL_RATE = 0.875
export const gravity = (n) => (9.28 + Math.min(n, 24) * 0.49) * BALL_RATE ** 2
// Step a free ball. Wall contacts have tangential damping. The tape is a rounded
// edge, so a clipped net can tip the ball either way. Returns the losing side.
export function flight(b, dt = DT) {
  if (b.delay > 0) {
    b.delay = Math.max(0, b.delay - dt)
    return -1
  }
  b.smash = Math.max(0, b.smash - dt)
  b.net = Math.max(0, b.net - dt)
  b.spin += dt * (BALL_RATE + 0.55 * Math.hypot(b.vx, b.vz))
  const oldZ = b.z
  const g = gravity(b.hits)
  b.x += b.vx * dt
  b.z += b.vz * dt
  b.y += (b.vy - 0.5 * g * dt) * dt
  b.vy -= g * dt
  if (Math.abs(b.x) > W - BR) {
    b.x = Math.sign(b.x) * (W - BR)
    b.vx *= -0.63
    b.vz *= 0.94
  }
  if (Math.abs(b.z) > L - BR) {
    b.z = Math.sign(b.z) * (L - BR)
    b.vz *= -0.54
    b.vx *= 0.93
  }
  const dy = Math.max(0, b.y - NET)
  if (Math.abs(b.z) < BR && dy < BR) {
    const dist = Math.hypot(dy, b.z)
    if (dist < BR) {
      let ny = dy / (dist || 1),
        nz = b.z / (dist || 1)
      if (Math.abs(nz) < 0.04) {
        nz = 0.06 * (Math.sign(b.vz) || Math.sign(oldZ) || 1)
      }
      const vn = b.vy * ny + b.vz * nz
      b.z = nz * (BR + 0.001)
      if (ny > 0) b.y = NET + ny * (BR + 0.001)
      if (vn < 0) {
        b.vy -= 1.46 * vn * ny
        b.vz -= 1.46 * vn * nz
        if (ny > 0.98 && Math.abs(b.vz) < 0.8 * BALL_RATE) b.vz = Math.sign(nz) * 0.85 * BALL_RATE
        if (vn < -0.5) b.net = 0.13
      }
    }
  }
  const ground = BR + floorAt(b.x, b.z)
  if (b.y <= ground) {
    b.y = ground
    return b.z > 0 ? 0 : 1
  }
  return -1
}
export function contact(b, p, i) {
  if (b.delay > 0 || p.lock > 0 || p.recover > 0.08 || b.z * side(i) < -0.09) return false
  const dive = p.dive > 0
  const dx = b.x - p.x - (dive ? 0.52 * p.fx : 0),
    dz = b.z - p.z - (dive ? 0.52 * p.fz : 0)
  const dy = Math.max(0, b.y - p.y - (dive ? 0.92 : 1.01))
  const r2 = dx * dx + dz * dz
  const reach = BR + (dive ? 0.53 : 0.445)
  if (dy * dy + r2 > reach * reach || b.y < p.y - 0.2) return false
  if (b.vy > BALL_RATE && b.y > p.y + 1.2 && b.hits > 0 && b.last === i) return false
  const offset = clamp(Math.sqrt(r2) / reach, 0, 1)
  const speed = Math.min(1, Math.hypot(p.vx, p.vz) / SPEED)
  // The heading at contact controls azimuth. A centered touch buys time,
  // grazing the ball near its equator or diving trades lift for range.
  const lift = p.air ? clamp((p.vy + 2) / 9, 0, 1) : 0
  const h = dive ? 8.2 + 2.18 * offset : 1.42 + offset * 4.62 + speed * 1.38 + (p.air ? 0.79 : 0)
  b.vx = p.fx * h
  b.vz = p.fz * h
  b.vy = dive ? 5.5 - 2 * offset : 9.42 - 4.27 * offset ** 1.65 + lift * 1.04
  // At the tape a sufficiently high diving player can drive downward.
  if (dive && b.y > NET + BR + 0.1 && Math.abs(b.z) < 2.05 && p.fz * side(i) < -0.35)
    b.vy = 2.54 - 2.71 * offset
  b.vx *= BALL_RATE
  b.vy *= BALL_RATE
  b.vz *= BALL_RATE
  b.smash = dive ? 0.42 : 0
  b.hits++
  b.chain = b.last === i ? b.chain + 1 : 1
  b.last = i
  p.lock = 0.235
  p.impact = 0.17
  return true
}
export function serve(g, server = g.server, delay = 1.96, x = 0, z = 4.65) {
  g.server = server
  g.ball = ball(server, x, z, delay)
}
export function step(g, inputs, emit = () => {}) {
  if (g.finished) return
  g.tick++
  if (g.countdown > 0) {
    g.countdown = Math.max(0, g.countdown - DT)
    return
  }
  if (!g.practice && !g.ot) {
    g.time = Math.max(0, g.time - DT)
    if (g.time < 1e-6) {
      g.time = 0
      if (g.score[0] !== g.score[1]) {
        g.finished = true
        emit('end')
        return
      }
      g.ot = true
      emit('overtime')
    }
  }
  g.point = Math.max(0, g.point - DT)
  for (let i = 0; i < 2; i++) {
    const p = g.players[i],
      wasAir = p.air,
      wasDive = p.dive
    move(p, i, inputs[i])
    if (!wasDive && p.dive) emit('dive', i)
    else if (wasAir !== p.air) emit(wasAir ? 'land' : 'jump', i)
  }
  const b = g.ball,
    vy = b.vy,
    vx = b.vx,
    vz = b.vz,
    net = b.net,
    delay = b.delay
  const lost = flight(b)
  if (delay > 0 && b.delay === 0) emit('serve', g.server)
  if (b.net > net) emit('net')
  else if ((vx * b.vx < 0 || vz * b.vz < 0) && vy !== 0) emit('wall')
  if (lost < 0) {
    for (let i = 0; i < 2; i++)
      if (contact(b, g.players[i], i)) {
        g.stats[i].hits++
        if (b.smash) g.stats[i].dives++
        g.best = Math.max(g.best, b.hits)
        emit(b.smash ? 'smash' : 'hit', i)
        break
      }
    return
  }
  const win = 1 - lost
  g.score[win]++
  g.rallies++
  g.point = 1.05
  if (b.last === win && b.chain === b.hits) g.stats[win].aces++
  emit('point', win, b)
  if (g.ot) {
    g.finished = true
    emit('end')
    return
  }
  serve(g, g.practice ? 0 : win, g.practice ? 1.01 : 1.96)
}
