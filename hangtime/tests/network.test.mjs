import test from 'node:test'
import assert from 'node:assert/strict'
import { Prediction } from '../src/prediction.js'
import { createGame, move, step, empty, DT } from '../src/sim.js'

test('newer jump and dive inputs survive older network snapshots', () => {
  for (const action of ['jump', 'dive']) {
    const history = new Prediction()
    const host = createGame({ countdown: 0 }),
      prev = structuredClone(host)
    const press = { ...empty(), [action]: true }
    history.push(press)
    move(prev.players[1], 1, press)
    for (let j = 0; j < 4; j++) {
      history.push(empty())
      move(prev.players[1], 1, empty())
    }
    const copy = structuredClone(host)
    history.correct(copy, prev, 0, 80)
    assert.equal(copy.players[1].air, true)
    assert.equal(copy.players[1].y, prev.players[1].y)
    assert.deepEqual(copy.score, host.score)
    step(host, [empty(), press])
    const confirmed = structuredClone(host)
    history.correct(confirmed, prev, 1, 80)
    assert.deepEqual(confirmed.players[1], prev.players[1])
  }
})
test('prediction remains bounded during stalls and cannot award a point', () => {
  const g = createGame({ countdown: 0 })
  Object.assign(g.ball, { y: 1.24, vy: -7, z: -4, delay: 0 })
  const history = new Prediction()
  for (let i = 0; i < 240; i++) history.push({ x: 1, z: 0 })
  assert.equal(history.pending.length, 36)
  history.correct(g, structuredClone(g), 186, 900)
  assert.ok(g.players[1].x < 1.3)
  assert.deepEqual(g.score, [0, 0])
  assert.ok(!g.finished)
  history.clear()
  assert.equal(history.pending.length, 0)
})
test('prediction reconciles to the same player after a simulated round trip', () => {
  for (const delay of [1, 5, 9, 14]) {
    const rtt = 2 * delay * DT * 1000,
      history = new Prediction()
    const host = createGame({ countdown: 0 }),
      inputs = [],
      frames = []
    let client = structuredClone(host)
    for (let t = 0; t < 300; t++) {
      const u = { x: t < 52 ? 0.57 : 0, z: t < 45 ? 0.82 : 0, jump: t === 15, dive: t === 43 }
      inputs.push(u)
      history.push(u)
      move(client.players[1], 1, u)
      step(host, [empty(), inputs[t - delay] || empty()])
      if (t % 4 === 0) frames.push([t + delay, structuredClone(host), Math.max(0, t - delay + 1)])
      if (frames[0]?.[0] === t) {
        const [, frame, ack] = frames.shift()
        history.correct(frame, client, ack, rtt)
        client = frame
      }
      if (t >= 19 && t <= 46) assert.ok(client.players[1].air, 'jump lost at tick ' + t)
    }
    assert.ok(Math.abs(client.players[1].x - host.players[1].x) < 0.005)
    assert.ok(Math.abs(client.players[1].z - host.players[1].z) < 0.005)
    assert.equal(client.players[1].air, false)
  }
})
