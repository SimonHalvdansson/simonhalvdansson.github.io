// The guest can send movement, pause and rematch requests. Only the host can
// send a simulation state. Check data before it reaches rendering and audio.
import { clamp } from './sim.js'

const axis = (v) => (Number.isFinite(v) ? clamp(v, -1, 1) : 0)
export function command(m) {
  return { x: axis(m.x), z: axis(m.z), jump: m.jump === true, dive: m.dive === true }
}
const sideNumber = (n) => n === 0 || n === 1
const pair = (v, test) => Array.isArray(v) && v.length === 2 && v.every(test)
const count = (n) => Number.isSafeInteger(n) && n >= 0 && n < 1e7
const range = (n, lo, hi) => Number.isFinite(n) && n >= lo && n <= hi
const xyz = (v) => v && range(v.x, -8, 8) && range(v.y, -1, 16) && range(v.z, -10, 10)
const body = (v) => xyz(v) && ['vx', 'vy', 'vz'].every((k) => range(v[k], -32, 32))
const player = (p) =>
  body(p) &&
  typeof p.air === 'boolean' &&
  range(p.fx, -1.01, 1.01) &&
  range(p.fz, -1.01, 1.01) &&
  ['dive', 'recover', 'lock', 'impact', 'squash', 'buffer'].every((k) => range(p[k], 0, 2)) &&
  range(p.stride, 0, 1e7)
const stats = (v) => v && count(v.hits) && count(v.dives) && count(v.aces)
export function valid(s) {
  const b = s?.ball
  return !!(
    s &&
    count(s.tick) &&
    range(s.countdown, 0, 4) &&
    range(s.time, 0, 180) &&
    range(s.duration, 1, 180) &&
    typeof s.finished === 'boolean' &&
    typeof s.ot === 'boolean' &&
    sideNumber(s.server) &&
    range(s.point, 0, 2) &&
    count(s.rallies) &&
    body(b) &&
    range(b.spin, 0, 1e7) &&
    count(b.hits) &&
    count(b.chain) &&
    (b.last === -1 || sideNumber(b.last)) &&
    ['delay', 'smash', 'net'].every((k) => range(b[k], 0, 2)) &&
    pair(s.players, player) &&
    pair(s.score, count) &&
    count(s.best) &&
    pair(s.stats, stats)
  )
}
export function validEffect(m) {
  if (['wall', 'net', 'overtime'].includes(m.event)) return m.pos === undefined
  if (!sideNumber(m.id)) return false
  if (m.event === 'point') return !!xyz(m.pos)
  return ['serve', 'jump', 'dive', 'land', 'hit', 'smash'].includes(m.event) && m.pos === undefined
}
