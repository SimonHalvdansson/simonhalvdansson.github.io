// Construct the same static mesh buffers and run location-specific animations
// in Node. Sign lettering and the stripe gradient are the only canvas work.
import test from 'node:test'
import assert from 'node:assert/strict'
import { Group, MeshBasicMaterial, PerspectiveCamera, Vector3 } from 'three'
import { dispose } from '../src/kit.js'
import { district } from '../src/model.js'
import { courts } from '../src/court.js'
import { roofline } from '../src/clearance.js'
import { views, poseFor } from '../src/viewpoints.js'
import { Explorer } from '../src/explore.js'
import { slussen } from '../src/slussen.js'
import { campus } from '../src/campus.js'
import { drevviken } from '../src/lake.js'
import { winter } from '../src/winter.js'
import { torg } from '../src/torg.js'
import { synthCity } from '../src/frequency.js'
import { school } from '../src/school.js'
import { shipping } from '../src/boats.js'

const constructors = {
  stockholm: slussen,
  lund: campus,
  tyreso: drevviken,
  ntnu: winter,
  bcg: torg,
  harmonic: synthCity,
  varmdo: school
}
const ctx = { fillText() {}, fillRect() {}, createLinearGradient: () => ({ addColorStop() {} }) }
globalThis.document = { createElement: () => ({ getContext: () => ctx }) }
globalThis.window = { addEventListener() {} }

for (const [id, c] of courts.entries()) {
  test(c.label + ' has real geometry all around the court and a safe orbit at each landmark', () => {
    const model = new Group(),
      props = new Group(),
      animate = []
    const b = district(model, new MeshBasicMaterial(), 4098 + c.music, !!c.water)
    constructors[c.id](b, props, animate)
    if (c.id === 'stockholm' || c.id === 'tyreso') shipping(b, props, animate, c.id)
    b.end()
    const quarters = [0, 0, 0, 0]
    let total = 0
    for (const chunk of model.children) {
      const g = chunk.geometry
      if (!g?.attributes.tint) continue
      const { position, normal, tint } = g.attributes
      assert.equal(position.count, tint.count)
      assert.equal(position.count, normal.count)
      assert.ok(position.count < 65536)
      assert.ok(Number.isFinite(g.boundingSphere.radius))
      const p = position.array
      for (let k = 0; k < p.length; k += 3) {
        const x = p[k],
          y = p[k + 1],
          z = p[k + 2]
        if (!Number.isFinite(x + y + z)) assert.fail('Invalid model vertex')
        if (y > 2 && Math.max(Math.abs(x), Math.abs(z)) > 17) quarters[Number(x > 0) + 2 * Number(z > 0)]++
      }
      let max = -1
      for (const i of g.index.array) max = Math.max(max, i)
      assert.ok(max < position.count)
      total += g.index.count / 3
    }
    assert.ok(total > 10000)
    assert.ok(quarters.every((n) => n > 500))
    assert.ok(animate.length)
    for (const t of [0, 0.25, 7, 19.3, 43, 152, 2048]) {
      for (const step of animate) step(t, 0.37, null)
      props.updateMatrixWorld()
      props.traverse((p) => assert.ok(p.matrixWorld.elements.every(Number.isFinite)))
    }
    const map = { neighborhood: model, clearance: roofline(model, id) }
    const viewer = new Explorer({ addEventListener() {} })
    viewer.blend = 1
    for (let i = 0; i < views[id].length; i++) {
      const { pose, name } = poseFor(id, i + 1)
      viewer.pos = pose
      for (const aspect of [393 / 852, 16 / 9]) {
        const cam = new PerspectiveCamera(52, aspect, 0.075, 320)
        viewer.apply(cam, map, id)
        cam.updateMatrixWorld()
        const pos = cam.position,
          focus = new Vector3(pose.x, pose.target, pose.z).project(cam)
        assert.ok(pos.y > map.clearance(pos.x, pos.z) + 1.812, name)
        assert.ok(Math.abs(focus.x) < 1e-4 && Math.abs(focus.y) < 1e-4 && focus.z < 1, name)
      }
    }
    dispose(model)
    dispose(props)
  })
}
