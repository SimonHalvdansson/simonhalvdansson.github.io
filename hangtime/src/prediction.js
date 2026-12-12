import { DT, move, flight, clamp } from './sim.js'

// A late snapshot must not erase a local jump, then play that jump a second
// time when its acknowledgment arrives. Keep unconfirmed inputs at 120 Hz,
// including one-tick actions. The host is the sole judge of contacts and points.
export class Prediction {
  constructor() {
    this.serial = 0
    this.pending = []
  }
  clear() {
    this.pending.length = 0
  }
  push(input) {
    this.pending.push({ input, serial: ++this.serial })
    if (this.pending.length > 36) this.pending.shift()
    return this.serial
  }
  correct(snapshot, previous, ack, ms) {
    if (!Number.isSafeInteger(ack) || ack < 0 || ack > this.serial) return
    const pending = this.pending
    while (pending.length && pending[0].serial <= ack) pending.shift()
    if (snapshot.finished || snapshot.countdown) return
    const p = snapshot.players[1]
    const latency = clamp(Math.round(ms / (1000 * DT)), 0, 24)
    let start = Math.max(0, pending.length - latency)
    for (let j = 0; j < start; j++) {
      const u = pending[j].input
      if (u.jump || u.dive) {
        start = j
        break
      }
    }
    for (let j = start; j < pending.length; j++) move(p, 1, pending[j].input)
    const old = previous.players[1]
    if (Math.hypot(old.x - p.x, old.z - p.z) < 1.5) {
      p.x += (old.x - p.x) * 0.62
      p.z += (old.z - p.z) * 0.62
      if (old.air && p.air && Math.abs(old.y - p.y) < 0.55) p.y += (old.y - p.y) * 0.44
    }
    // The receiving player sees the descent slightly ahead, allowing time
    // for their return input to travel to the host. Never award a local point.
    const b = snapshot.ball
    const lead = Math.min(13, Math.round(latency * (b.z < 0 ? 0.83 : 0.5)))
    for (let j = 0; j < lead; j++) if (flight(b) !== -1) break
  }
}
