import { DT, side, clamp, W, L, BR, flight, floorAt, empty, SPEED, rng } from './sim.js'
import model from './weights.js'

// Ratings are calibrated in training/ladder.mjs. Names are the difficulty levels.
export const levels = [
  { name: 'Rookie', reaction: 0.38, error: 0.84, pace: 0.76, slip: 0.18, read: 0.205, skill: 0.1 },
  { name: 'Club', reaction: 0.305, error: 0.68, pace: 0.85, slip: 0.13, read: 0.165, skill: 0.28 },
  { name: 'Rival', reaction: 0.225, error: 0.5, pace: 0.92, slip: 0.092, read: 0.135, skill: 0.49 },
  { name: 'Ace', reaction: 0.16, error: 0.33, pace: 0.97, slip: 0.047, read: 0.095, skill: 0.71 },
  { name: 'Legend', reaction: 0.069, error: 0.1, pace: 1, slip: 0.004, read: 0.05, skill: 0.975 }
]
// Predict a descending ball, including exact net and wall bounces. Until someone
// strikes it again, no simulation state beyond the visible ball is required.
export function predict(b, i) {
  const q = { ...b, delay: 0 },
    s = side(i)
  let best
  for (let k = 1; k <= 160; k++) {
    const landed = flight(q, 0.016667)
    if (q.z * s > 0 && q.vy < 0) {
      const h = q.y - floorAt(q.x, q.z)
      if (h < BR + 2.59 && !best) best = { highX: q.x, highZ: q.z, highT: b.delay + k / 60, high: h }
      if (h < BR + 1.46 || landed >= 0) {
        return { ...best, x: q.x, z: q.z, t: b.delay + k / 60, vy: q.vy, vx: q.vx, vz: q.vz }
      }
    }
    if (landed >= 0) return null
  }
  return null
}
function values(v, params) {
  for (let k = 0; k < params.length; k++) {
    const { w, b } = params[k]
    const o = b.slice()
    for (let j = 0; j < b.length; j++) {
      const row = w[j]
      let a = b[j]
      for (let m = 0; m < v.length; m++) a += v[m] * row[m]
      o[j] = k < params.length - 1 ? Math.tanh(a) : a
    }
    v = o
  }
  return v
}
// 0: soft set. 1-3: three deep lanes. 4-6: shorter drives. 7-9: diving attacks.
function baseline(q, p, opp, b, s, r) {
  const lane = opp.x > 0.6 ? 0 : opp.x < -0.6 ? 2 : r() < 0.5 ? 0 : 2
  if (q.z * s > 4.2 && b.hits < 4 && r() < 0.55) return 0
  if (q.z * s < 2.35 && q.high > BR + 1.7 && r() < 0.65) return 7 + lane
  return (r() < 0.7 ? 1 : 4) + lane
}
export class Bot {
  constructor(i, level = 2, seed = 13, { weights = model, explore = 0 } = {}) {
    this.i = i
    this.cfg = levels[level]
    this.r = rng(seed)
    this.weights = weights
    this.explore = explore
    this.tick = -1
    this.plan = null
    this.prev = empty()
    this.seen = null
    this.hits = -1
    this.intent = null
    this.cool = 0
  }
  choose(g, q) {
    const { i, cfg, r } = this,
      p = g.players[i],
      opp = g.players[1 - i],
      b = g.ball,
      s = side(i)
    const features = [
      q.x / W,
      (s * q.z) / L,
      q.vx / 10,
      (q.vz * s) / 10,
      q.vy / 14,
      opp.x / W,
      (-s * opp.z) / L,
      opp.vx / 6,
      (-s * opp.vz) / 6,
      Math.min(1, b.hits / 10),
      q.high / (BR + 2.65),
      p.x / W,
      (s * p.z) / L,
      Math.min(1, q.t / 1.4),
      cfg.skill,
      Math.min(b.chain / 3, 1)
    ]
    let a = baseline(q, p, opp, b, s, r)
    if (this.weights?.[0]?.w[0].length === features.length && r() < cfg.skill) {
      const scores = values(features, this.weights)
      const noise = 0.19 + 0.08 * (1 - cfg.skill)
      let best = -Infinity
      for (let n = 0; n < scores.length; n++) {
        let v = scores[n] + noise * (r() - 0.5)
        if (n > 0) v += 0.038 * Math.abs((((n - 1) % 3) - 1) * 4.8 - opp.x)
        if (n >= 7 && q.z * s < 2.15) v += 0.17
        if (n === 0 && (b.chain >= 2 || q.z * s < 2.7)) v -= 2
        if (v > best) {
          best = v
          a = n
        }
      }
    }
    if (this.explore > 0 && r() < this.explore) a = Math.floor(r() * 10)
    this.intent = { features, a }
    const lane = ((a - 1) % 3) - 1,
      set = a === 0
    const dive = a >= 7,
      jump = (a >= 1 && a < 4) || dive
    const tx = set ? clamp(q.x * 0.75, -3, 3) : lane * (dive ? 5.6 : 4.85)
    const tz = set ? 1.2 : dive ? -4.7 : a < 4 ? -7.6 : -4.8
    const x = q.highX ?? q.x,
      z = q.highZ ?? q.z
    const ox = jump ? x : q.x,
      oz = jump ? z : q.z
    const angle = Math.atan2(tx - ox, s * oz - tz) + (r() - 0.5) * cfg.error * 0.42
    const fx = Math.sin(angle),
      fz = -s * Math.cos(angle)
    const err = cfg.error * (r() < cfg.slip ? 2.8 : 1)
    const off = set ? 0.035 : dive ? 0.66 : a < 4 ? 0.41 : 0.59
    const reach =
      jump && q.high > BR + 1.84 && Math.hypot(x - p.x, z - p.z) < SPEED * cfg.pace * (q.highT + 0.08)
    const time = reach ? q.highT : q.t
    const xx = reach ? x : q.x,
      zz = reach ? z : q.z
    return {
      x: clamp(xx - off * fx + (r() * 2 - 1) * err, -W + 0.39, W - 0.39),
      z: s * clamp(zz * s - off * fz * s + (r() * 2 - 1) * err, 0.42, L - 0.39),
      fx,
      fz,
      set,
      at: g.tick + time / DT,
      jump: reach,
      dive: reach && dive,
      mistime: (r() - 0.5) * cfg.error * 0.39
    }
  }
  input(g) {
    const { cfg, i } = this,
      b = g.ball,
      p = g.players[i],
      s = side(i)
    const t = g.tick
    if (g.countdown > 0) return empty()
    if (this.seen !== b || this.hits !== b.hits) {
      this.seen = b
      this.hits = b.hits
      this.plan = null
      this.intent = null
      this.tick = t + Math.round((cfg.reaction * (0.73 + this.r() * 0.54)) / DT)
      this.prev = empty()
    }
    if (t < this.tick) return this.prev
    this.tick = t + Math.round(cfg.read / DT)
    let u = empty()
    if (!this.plan) {
      const q = predict(b, i)
      if (q) this.plan = this.choose(g, q)
      else this.plan = { defend: true }
    }
    const plan = this.plan
    let tx = plan.x,
      tz = plan.z
    if (plan.defend) {
      tx = clamp(b.x * 0.36, -2.2, 2.2)
      tz = 3.65 * s
    }
    const dx = tx - p.x,
      dz = tz - p.z,
      d = Math.hypot(dx, dz)
    const speed = cfg.pace * clamp(d / (SPEED * (0.05 + cfg.read * 0.7)), 0, 1)
    if (d > 0.065) {
      u.x = (speed * dx) / d
      u.z = (speed * dz) / d
    }
    if (!plan.defend) {
      const eta = (plan.at - t) * DT + plan.mistime
      if (eta < 0.3 && plan.jump && d < 1.65 && !p.air && eta > -0.04) {
        u.jump = true
        plan.jump = false
      }
      if (eta < 0.047 && b.y - p.y < BR + 1.91 && plan.dive && d < 1.25 && p.air) {
        u.dive = true
        plan.dive = false
      }
      if (eta < 0.1 + cfg.read * 0.33 && d < 0.8 && eta > -0.18) {
        const pace = plan.set ? 0.1 : u.dive ? 0.93 : 0.38
        u.x = plan.fx * pace
        u.z = plan.fz * pace
      } else if (
        eta < 0.075 &&
        d > 0.96 &&
        d < 2.95 &&
        !p.air &&
        !plan.defend &&
        Math.abs(b.z - p.z) + Math.abs(b.x - p.x) > 1.2 &&
        this.r() < cfg.skill
      )
        u.dive = true
      if (eta < -0.18) {
        this.plan = null
      }
    }
    this.prev = { ...u, jump: false, dive: false }
    return u
  }
}
