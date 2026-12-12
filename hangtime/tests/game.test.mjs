import test from 'node:test'
import assert from 'node:assert/strict'
import {
  DT,
  W,
  L,
  BR,
  NET,
  SPEED,
  createGame,
  empty,
  move,
  ball,
  flight,
  contact,
  step,
  gravity,
  floorAt,
  rng
} from '../src/sim.js'
import { command, valid, validEffect } from '../src/protocol.js'
import { Bot, predict } from '../src/bot.js'
import weights from '../src/weights.js'
const hold = () => [empty(), empty()]
const tick = (g, n, inputs = hold(), events = []) => {
  for (let i = 0; i < n; i++) step(g, inputs, (t, id, pos) => events.push({ t, id, pos }))
  return events
}
const approx = (a, b, epsilon = 0.00001) => assert.ok(Math.abs(a - b) <= epsilon, `${a} differs from ${b}`)
const fresh = () => createGame({ countdown: 0 })

test('a countdown freezes both players, the ball and the clock', () => {
  const g = createGame()
  tick(g, 240, [{ x: 1, z: 1, jump: true }, empty()])
  assert.equal(g.players[0].x, 0)
  assert.equal(g.ball.delay, ball(0).delay)
  assert.equal(g.time, 100)
  tick(g, 480)
  assert.equal(g.score[1], 1)
  assert.equal(g.server, 1)
  assert.ok(g.ball.z < 0)
})

test('centering changes height, facing changes azimuth, and dives are faster', () => {
  function strike(dx, dive = false) {
    const { players, ball: b } = fresh(),
      p = players[0]
    Object.assign(p, { fx: 0.6, fz: -0.8, dive: dive ? 0.2 : 0 })
    Object.assign(b, { delay: 0, y: 1.8, x: dx, z: p.z, vy: -5 })
    assert.equal(contact(b, p, 0), true)
    approx(b.vx / b.vz, -0.75)
    assert.equal(contact(b, p, 0), false)
    return b
  }
  const set = strike(0),
    drive = strike(1.2),
    smash = strike(0.6, true)
  assert.ok(set.vy > drive.vy && Math.abs(set.vz) < Math.abs(drive.vz))
  assert.ok(smash.smash > 0 && Math.abs(smash.vz) > Math.abs(drive.vz))
  assert.ok(gravity(15) > gravity(1))
})

test('a centered serve sets the next touch in front of the net', () => {
  const g = fresh(),
    p = g.players[0]
  p.z = g.ball.z
  for (let j = 0; j < 500 && !g.ball.hits; j++) step(g, hold())
  assert.equal(g.ball.hits, 1)
  const q = predict(g.ball, 0)
  assert.ok(q.z > 0.4 && q.z < 2.5 && q.t > 1.5)
  p.z = q.z
  for (let j = 0; j < 300 && g.ball.hits === 1; j++) step(g, hold())
  assert.equal(g.ball.hits, 2)
  assert.equal(g.ball.chain, 2)
})
test('jump apex, attack reach, recovery lock and no turbo diagonal', () => {
  const p = fresh().players[0]
  move(p, 0, { ...empty(), jump: true })
  let apex = 0
  for (let i = 0; i < 110; i++) {
    move(p, 0, empty())
    apex = Math.max(apex, p.y)
  }
  assert.ok(apex > 1.15 && apex < 1.3)
  assert.equal(p.air, false)
  move(p, 0, { x: 1, z: -1, dive: true })
  assert.ok(p.dive > 0)
  for (let i = 0; i < 42; i++) move(p, 0, empty())
  assert.ok(p.recover > 0 && p.dive === 0)
  move(p, 0, { ...empty(), jump: true })
  assert.equal(p.air, false)
  for (let i = 0; i < 500; i++) move(p, 0, { x: 1, z: -1 })
  approx(Math.hypot(p.vx, p.vz), SPEED)
  approx(p.x, W - 0.38)
  approx(p.z, 0.4)
  approx(p.y, floorAt(p.x, p.z))
})
test('net blocks low passes, tips edge hits, permits high shots', () => {
  for (const s of [-1, 1]) {
    const hit = (y) => {
      let b = ball(0, 0, s * (BR + 0.02), 0)
      Object.assign(b, { y, vy: -1, vz: -8 * s })
      flight(b)
      return b
    }
    assert.ok(hit(NET - 0.4).vz * s > 0)
    let b = hit(NET + 0.24)
    assert.ok(b.net > 0 && b.vy > 0)
    b = hit(NET + BR + 1.8)
    for (let k = 0; k < 28; k++) flight(b)
    assert.ok(b.z * s < 0)
    Object.assign(b, { x: s * (W - BR - 0.001), vx: 6 * s, y: 4, z: 3 * s })
    flight(b)
    approx(b.vx, -3.78 * s)
    assert.ok(Math.abs(b.x) <= W - BR)
  }
})

test('court corners and side boundaries reflect identically', () => {
  const a = ball(0, 1.3, 7, 0),
    b = ball(1, -1.3, 7, 0)
  Object.assign(a, { vx: 7, vz: 5 })
  Object.assign(b, { vx: -7, vz: -5 })
  for (let t = 0; t < 200; t++) {
    const x = flight(a),
      y = flight(b)
    approx(a.x, -b.x)
    approx(a.z, -b.z)
    approx(a.y, b.y)
    if (x !== -1) {
      assert.equal(y, 1 - x)
      return
    }
  }
  assert.fail('ball did not land')
})
test('expiry, sudden death, and practice use distinct rules', () => {
  let g = fresh()
  g.time = DT
  g.score = [1, 1]
  const e = tick(g, 1)
  assert.equal(g.ot, true)
  assert.ok(!g.finished)
  assert.equal(e[0].t, 'overtime')
  tick(g, 500)
  assert.ok(g.finished)
  assert.deepEqual(g.score, [1, 2])
  const ended = JSON.stringify(g)
  tick(g, 90)
  assert.equal(ended, JSON.stringify(g))
  g = fresh()
  g.time = DT
  g.score = [2, 1]
  tick(g, 1)
  assert.ok(g.finished && !g.ot)
  g = createGame({ practice: true, countdown: 0 })
  tick(g, 60 / DT)
  assert.ok(!g.finished && !g.ot && g.rallies > 10 && g.ball.z > 0)
})
test('game messages admit native states and reject malformed data', () => {
  const g = fresh()
  assert.ok(valid(g))
  for (const bad of [
    null,
    {},
    { ...g, score: [0, '2'] },
    { ...g, finished: 1 },
    { ...g, time: NaN },
    { ...g, ball: { ...g.ball, y: Infinity } },
    { ...g, players: [g.players[0], null] },
    { ...g, stats: [g.stats[0], { hits: '<span>', dives: 0, aces: 0 }] }
  ])
    assert.equal(valid(bad), false)
  assert.deepEqual(command({ x: -20, z: NaN, jump: 1, dive: true }), { x: -1, z: 0, jump: false, dive: true })
  assert.ok(!validEffect({ event: 'jump' }))
  assert.ok(!validEffect({ event: 'smash', id: 0, pos: {} }))
  assert.ok(validEffect({ event: 'point', id: 0, pos: g.ball }))
})
test('the packaged value function has a finite value for every shot lane', () => {
  assert.deepEqual(
    weights.map((l) => [l.w[0].length, l.b.length]),
    [
      [16, 48],
      [48, 32],
      [32, 10]
    ]
  )
  for (const layer of weights) {
    assert.ok(layer.b.every(Number.isFinite))
    assert.ok(layer.w.flat().every(Number.isFinite))
  }
})
test('deterministic self-play stays in bounds and produces all valid network states', () => {
  const r = rng(84)
  for (let level = 0; level < 5; level++) {
    const g = fresh(),
      seed = Math.floor(r() * 1e6)
    g.server = 0
    const bots = [new Bot(0, level, seed), new Bot(1, 4 - level, seed + 1)]
    const twin = fresh(),
      other = [new Bot(0, level, seed), new Bot(1, 4 - level, seed + 1)]
    for (let i = 0; !g.finished && i < 22000; i++) {
      step(
        g,
        bots.map((bot) => bot.input(g)),
        (event, id, pos) => {
          if (event !== 'end') assert.ok(validEffect({ event, id, pos }), event)
        }
      )
      step(
        twin,
        other.map((bot) => bot.input(twin))
      )
      if (i % 8 === 0) {
        assert.ok(valid(g))
        for (const [j, p] of g.players.entries()) {
          assert.ok(Math.abs(p.x) < W && Math.abs(p.z) < L && p.z * (1 - 2 * j) >= 0.4)
        }
      }
    }
    assert.ok(g.finished && g.best >= 2 && g.rallies > 0)
    assert.deepEqual(g, twin)
  }
})

test('the slowed ball keeps its set distance while player movement stays at full speed', () => {
  for (const server of [0, 1]) {
    const g = createGame({ server, countdown: 0 })
    g.ball.delay = 0
    const p = g.players[server]
    p.z = g.ball.z
    for (let k = 0; k < 300 && !g.ball.hits; k++) step(g, hold())
    assert.equal(g.ball.hits, 1)
    const drop = g.tick
    approx(drop * DT, 1.267, 0.01)
    p.z = server ? -1.91 : 1.91
    for (let k = 0; k < 300 && g.ball.hits === 1; k++) step(g, hold())
    assert.equal(g.ball.hits, 2)
    approx((g.tick - drop) * DT, 2.208, 0.012)
    approx(Math.abs(g.ball.z), 1.906, 0.013)
    assert.equal(SPEED, 6.2)
    approx(g.duration - g.time, g.tick * DT, 0.011)
  }
})
