import test from 'node:test'
import assert from 'node:assert/strict'
import { Group, PerspectiveCamera, MeshBasicMaterial, Vector3 } from 'three'
import { Explorer } from '../src/explore.js'
import { views, poseFor } from '../src/viewpoints.js'
import { tourHash, readTour } from '../src/tour-link.js'
import { tramDistance } from '../src/sparvag.js'
import { roofline } from '../src/clearance.js'
import { start, district, BRICK } from '../src/model.js'
import { distance } from '../src/globe.js'
import { Travel, shot } from '../src/journey.js'
import { createGame } from '../src/sim.js'
import { follow } from '../src/camera.js'

const neutral = { look: { x: 0, y: 0, zoom: 0 }, panX: 0, panY: 0, keys: new Set() }
const gradient = () => ({ addColorStop() {} })
const ctx = { createLinearGradient: gradient, createRadialGradient: gradient, fillRect() {} }
function fixture() {
  const handlers = {},
    elements = { tour: {}, viewLabel: {} }
  globalThis.innerWidth = 1000
  globalThis.innerHeight = 700
  globalThis.window = { addEventListener() {} }
  globalThis.document = {
    createElement: () => ({ getContext: () => ctx }),
    body: { classList: { toggle() {} } },
    getElementById: (id) => elements[id]
  }
  const canvas = {
    addEventListener(k, f) {
      handlers[k] = f
    },
    setPointerCapture() {}
  }
  const send = (event, opts = {}) =>
    handlers[event]({ button: 0, pointerId: 1, clientX: 480, clientY: 380, preventDefault() {}, ...opts })
  const e = new Explorer(canvas)
  return { e, send, elements }
}
test('every flight takes the short arc, covers both scene cuts, and lands once', () => {
  fixture()
  const travel = new Travel()
  const render = { shadowMap: {}, clear() {}, render() {} }
  for (let a = 0; a < 7; a++)
    for (let b = 0; b < 7; b++) {
      if (a === b) continue
      const d = distance(a, b)
      assert.equal((a + d + 7) % 7, b)
      assert.equal(d, -distance(b, a))
      assert.ok(Math.abs(d) <= 3)
      travel.start(a, b)
      const { globe } = travel
      for (const aspect of [0.476, 16 / 9]) {
        let yaw
        for (const f of [0, 0.2, 0.36, 0.5, 0.66, 0.79, 1]) {
          globe.draw(render, f, aspect)
          const angle = globe.world.rotation.y
          if (yaw !== undefined) assert.ok((yaw - angle) * d >= 0)
          yaw = angle
          assert.equal(globe.world.rotation.z, 0)
          if (f === 0.66) {
            assert.ok(globe.pin.visible)
            globe.cam.updateMatrixWorld()
            const pin = globe.pin.position.clone().project(globe.cam)
            assert.ok(Math.abs(pin.x) < 1 && Math.abs(pin.y) < 1)
          }
        }
        const target = globe.endpoint.clone().applyMatrix4(globe.world.matrixWorld)
        assert.ok(Math.hypot(target.x, target.y) < 1e-6 && target.z > 0)
        assert.ok(!globe.pin.visible)
      }
      assert.ok(shot(Math.abs(d) === 1 ? 1.7 : 2, a, b).done)
      for (const hz of [30, 60, 120]) {
        travel.start(a, b)
        let prev = travel.state,
          cuts = 0
        for (let j = 0; j < 2 * hz; j++) {
          const s = travel.advance(1 / hz)
          assert.ok(s.t >= prev.t)
          if (s.world !== prev.world) {
            cuts++
            assert.ok(s.mist > 0.996 && prev.mist > 0.996)
          }
          if (prev.landed) assert.ok(s.landed)
          prev = s
        }
        assert.equal(cuts, 2)
        assert.ok(prev.world && prev.landed && prev.done && !prev.caption && !prev.altitude)
      }
    }
})
test('a drag, a pinch and a hidden-controls tap are distinct actions in Explore', () => {
  const { e, send, elements } = fixture()
  e.set(true)
  const initial = { ...e.goal }
  send('pointerdown')
  send('pointermove', { clientX: 610, clientY: 410 })
  assert.ok(e.goal.a < initial.a && e.goal.tilt > initial.tilt && !e.moving)
  send('pointerdown', { pointerId: 2, clientX: 270, clientY: 410 })
  send('pointermove', { pointerId: 2, clientX: 112, clientY: 410 })
  assert.ok(e.goal.radius < initial.radius)
  assert.ok(Math.hypot(e.goal.x, e.goal.z) > 0)
  send('pointercancel', { pointerId: 2 })
  send('lostpointercapture')
  assert.equal(e.points.size, 0)
  e.hide(true)
  assert.ok(elements.tour.inert)
  send('pointerdown')
  send('pointerup')
  assert.ok(!elements.tour.inert)
  e.locked = true
  const held = { ...e.goal }
  send('wheel', { deltaY: -616 })
  send('pointerdown')
  send('pointermove', { clientX: 281 })
  assert.deepEqual(e.goal, held)
  e.locked = false
  send('wheel', { deltaY: -616 })
  assert.ok(e.goal.radius < held.radius)
})
test('all neighborhood viewpoints settle on the named subject and wrap to orbit', () => {
  const { e } = fixture()
  const cam = new PerspectiveCamera(52, 16 / 9, 0.075, 320)
  e.set(true)
  let count = 0
  for (let id = 0; id < views.length; id++) {
    e.reset(id)
    for (let j = 1; j <= views[id].length; j++) {
      count++
      const { pose, name } = poseFor(id, j)
      e.jump(1)
      for (let k = 0; k < 121; k++) e.update(1 / 60, neutral, true)
      assert.equal(e.stopName, name)
      assert.equal(e.route, null)
      assert.ok(Math.abs(e.pos.x - pose.x) < 1e-6)
      assert.ok(Math.abs(e.pos.z - pose.z) < 1e-6)
      cam.position.set(0, 7, 16)
      cam.rotation.set(-0.32, 0, 0, 'YXZ')
      e.apply(cam)
      cam.updateMatrixWorld()
      const p = new Vector3(pose.x, pose.target, pose.z).project(cam)
      assert.ok(Math.abs(p.x) < 1e-4 && Math.abs(p.y) < 1e-4 && p.z < 1, name)
    }
    e.jump(1)
    e.update(0.016, neutral, false)
    assert.equal(e.stopName, 'Orbit')
    assert.equal(e.route, null)
    e.jump(-1)
    assert.equal(e.stop, views[id].length)
  }
  assert.equal(count, 48)
})
test('roof clearance follows real triangles, and a half-turn returns smoothly from behind the net', () => {
  const g = new Group(),
    world = start(g, new MeshBasicMaterial())
  world.block(0x886643, 13, 10, 24, 8, 20, 6)
  world.end()
  const field = roofline(g, 0)
  assert.ok(field(13, 24) >= 20 && field(7, 25) > 16 && field(0, -12) === 0)
  const { e } = fixture(),
    cam = new PerspectiveCamera(52, 16 / 9, 0.075, 320)
  const game = createGame()
  e.set(true)
  e.blend = 1
  e.pos = { ...e.pos, tilt: 0.31, a: Math.atan2(13, 24), radius: 28.8 }
  e.apply(cam, { neighborhood: g }, 1)
  assert.ok(cam.position.y >= 21)
  e.set(false)
  e.pos.a = Math.PI
  let prev
  for (let j = 0; j < 55; j++) {
    e.update(1 / 60, neutral, true)
    follow(cam, null, game, 0, 1 / 60, 0, Math.sin(j * 0.591) * 0.02)
    e.apply(cam)
    if (prev) assert.ok(prev.angleTo(cam.quaternion) < 0.212)
    prev = cam.quaternion.clone()
  }
  assert.equal(e.blend, 0)
})

test('large district cells remain indexed correctly and the mirror never removes detail from the main view', () => {
  const g = new Group(),
    world = district(g, new MeshBasicMaterial(), 42, true)
  for (let i = 0; i < 3000; i++) {
    world.block(0x3174a3, -4, 0, 3, 1, 1, 1, BRICK)
    world.pane(0x3174a3, -4, 0, 4, 0.08, 0.075, BRICK)
  }
  // Remote blocks and long roads should have separate frustum bounds.
  world.block(0x3174a3, 84, 0, 3, 1, 1, 1, BRICK)
  world.plane(0x3174a3, 0, 0, 3, 163, 3, BRICK)
  world.end()
  assert.ok(g.children.length >= 4)
  let n = 0,
    ref = 0
  const cam = new PerspectiveCamera()
  for (const m of g.children) {
    const geom = m.geometry,
      p = geom.attributes.position,
      i = geom.index
    assert.ok(i.array instanceof Uint16Array && p.count < 65536)
    assert.ok(geom.attributes.normal.normalized && geom.attributes.tint.normalized)
    assert.deepEqual([...geom.attributes.tint.array.slice(0, 4)], [0x31, 0x74, 0xa3, BRICK])
    for (const idx of i.array) assert.ok(idx < p.count)
    cam.userData.reflection = true
    m.onBeforeRender(null, null, cam)
    if (m.layers.isEnabled(5)) ref += Math.min(i.count, geom.drawRange.count)
    cam.userData.reflection = false
    m.onBeforeRender(null, null, cam)
    assert.ok(geom.drawRange.count >= i.count)
    n += i.count
  }
  assert.equal(n, (3000 * 14 + 14) * 3)
  assert.equal(ref, (3000 * 12 + 14) * 3)
  assert.equal(world.buf.cells.length, 0)
})
test('a portrait tour keeps a safe width across the full set of named landmarks', () => {
  const { e } = fixture()
  e.set(true)
  e.blend = 1
  for (const aspect of [320 / 568, 393 / 852, 768 / 1024, 1024 / 768, 16 / 9]) {
    const cam = new PerspectiveCamera(52, aspect, 0.075, 320)
    for (const [id, list] of views.entries()) {
      for (let j = 0; j < list.length; j++) {
        const { pose, name } = poseFor(id, j + 1)
        e.pos = pose
        e.apply(cam)
        cam.updateMatrixWorld()
        const d = pose.radius * 0.44
        const edge = new Vector3(
          pose.x + Math.cos(pose.a) * d,
          pose.target,
          pose.z - Math.sin(pose.a) * d
        ).project(cam)
        assert.ok(Math.abs(edge.x) <= 0.872, name + ' clipped on ' + aspect)
      }
    }
  }
})

test('links survive accented landmark names, leave room invites alone and ignore unknown views', () => {
  for (const [id, list] of views.entries()) {
    for (let stop = 0; stop <= list.length; stop++) {
      assert.deepEqual(readTour(tourHash(id, true, stop)), { id, exploring: true, stop })
    }
    assert.deepEqual(readTour(tourHash(id, false, 3)), { id, exploring: false, stop: 0 })
  }
  assert.equal(tourHash(1, true, 4), '#explore=lund/sparvagen')
  assert.equal(tourHash(1, true, 5), '#explore=lund/karhuset')
  assert.equal(readTour('#join=ABCD234&explore=lund'), null)
  assert.equal(readTour('#explore=missing'), null)
  assert.equal(readTour('#explore=lund/bad-stop').stop, 0)
})
test('both directions brake at LTH, dwell and pull away without sudden jumps near the platform', () => {
  for (const dir of [-1, 1]) {
    let prev,
      stopped = 0,
      passes = 0
    for (let j = 0; j < 60 * 66; j++) {
      const d = tramDistance(j / 60, dir, 103, 218)
      if (d === 103) stopped++
      if (prev !== undefined) {
        if (d === 103 && prev !== d) passes++
        if (Math.abs(d - 103) < 43 || Math.abs(prev - 103) < 43) {
          const v = (d - prev) * dir * 60
          assert.ok(v >= 0 && v < 9.621)
        }
      }
      prev = d
    }
    assert.ok(stopped >= 6 * 60 && passes >= 1)
  }
})
