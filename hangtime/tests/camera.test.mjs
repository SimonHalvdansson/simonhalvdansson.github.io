import test from 'node:test'
import assert from 'node:assert/strict'
import { PerspectiveCamera, Vector3 } from 'three'
import { follow } from '../src/camera.js'
import { createGame, serve, step, DT, BR } from '../src/sim.js'
import { Bot } from '../src/bot.js'

test('a high serve eases into frame even on the shortest practice reset', () => {
  for (const hz of [30, 60, 120])
    for (const aspect of [0.45, 1, 16 / 9])
      for (const id of [0, 1]) {
        const g = createGame({ countdown: 0 })
        const cam = new PerspectiveCamera(52, aspect, 0.075, 320)
        const side = id ? -1 : 1
        Object.assign(g.players[id], { x: -4.7 * side, z: side })
        Object.assign(g.ball, { y: BR, z: -6 * side, delay: 0 })
        let prev = follow(cam, null, g, id, 1 / hz, 0, 0.6)
        serve(g, id, 0.46)
        for (let i = 0; i <= hz / 2; i++) {
          const pitch = cam.rotation.x,
            fov = cam.fov
          g.ball.delay = Math.max(0, 0.46 - i / hz)
          prev = follow(cam, prev, g, id, 1 / hz, 0, 0.6)
          assert.ok(Math.abs(pitch - cam.rotation.x) < 0.85 / hz)
          assert.ok(Math.abs(fov - cam.fov) < 42 / hz)
        }
        cam.updateMatrixWorld()
        const b = g.ball
        const pos = new Vector3(b.x, b.y, b.z).project(cam)
        assert.ok(pos.y < 0.735 && Math.abs(pos.x) < 0.94)
      }
})

test('both views keep the ball out of the HUD in all aspect ratios', () => {
  const g = createGame({ countdown: 0, duration: 100 })
  const bots = [new Bot(0, 2), new Bot(1, 3)]
  const screens = [0.45, 0.565, 0.94, 1, 1.333, 1.778, 2.16].flatMap((aspect) =>
    [0, 1].map((id) => ({
      cam: new PerspectiveCamera(52, aspect, 0.075, 155),
      id,
      errors: 0,
      frames: 0,
      clipped: 0,
      feet: 0
    }))
  )
  const v = new Vector3()
  for (let k = 0; k < 12000; k++) {
    step(
      g,
      bots.map((b) => b.input(g))
    )
    if (k % 4) continue
    for (const screen of screens) {
      const { cam, id } = screen,
        b = g.ball,
        p = g.players[id]
      const turn = id ? Math.sin(k / 174) * (cam.aspect < 1 ? 0.32 : 0.64) : 0
      screen.prev = follow(cam, screen.prev, g, id, DT * 4, 0, turn)
      cam.updateMatrixWorld()
      if (b.delay) continue
      screen.frames++
      v.set(b.x, b.y, b.z).applyMatrix4(cam.matrixWorldInverse)
      const r = BR / (-v.z * Math.tan((cam.fov * Math.PI) / 360))
      v.applyMatrix4(cam.projectionMatrix)
      if (v.y + r > 0.76 && Math.abs(v.x) < 0.41 + r / cam.aspect) screen.errors++
      if (Math.abs(v.x) + r / cam.aspect > 1 || Math.abs(v.y) + r > 1) screen.clipped++
      v.set(p.x, p.y, p.z).project(cam)
      if (v.y < -0.95 || Math.abs(v.x) > 0.95) screen.feet++
    }
  }
  for (const { cam, id, frames, errors, clipped, feet } of screens) {
    assert.ok(frames > 1900)
    assert.deepEqual(
      { errors, clipped, feet },
      { errors: 0, clipped: 0, feet: 0 },
      `screen ${cam.aspect} player ${id}`
    )
  }
})

test('the court opens high above both baselines, in frame all the way through landing', () => {
  const g = createGame()
  for (const ar of [0.45, 1, 16 / 9, 2.22])
    for (const local of [0, 1]) {
      const cam = new PerspectiveCamera(52, ar, 0.075, 320)
      let prev,
        previous = 1e3
      for (let i = 192; i >= 0; i--) {
        prev = follow(cam, prev, g, local, 1 / 60, i / 192)
        const height = cam.position.y
        if (i === 192) assert.ok(height > 42)
        if (i < 192) assert.ok(previous - height < 1.34)
        assert.ok(height <= previous + 0.0001)
        assert.ok((local ? -1 : 1) * cam.position.z > 0)
        cam.updateMatrixWorld()
        const p = new Vector3(0, 1.72, 0).project(cam)
        assert.ok(Math.abs(p.x) < 0.46 && Math.abs(p.y) < 0.52)
        previous = height
      }
      assert.ok(previous < 15)
    }
})
