import test from 'node:test'
import assert from 'node:assert/strict'
import { Box3, Group } from 'three'
import { athlete } from '../src/players.js'
import { dispose } from '../src/kit.js'
import { appearance, validLook, preset, skin, opponent, teams, jerseys, roster } from '../src/roster.js'
import { createGame } from '../src/sim.js'

test('every character, kit and number round trips through storage and the room message', () => {
  assert.equal(roster.length, 20)
  assert.equal(jerseys.length, 10)
  assert.equal(new Set(roster.map((p) => p.id)).size, roster.length)
  assert.equal(new Set(jerseys.map((j) => j.id)).size, jerseys.length)
  const keys = new Set()
  for (const { id } of roster) {
    const p = preset(id)
    assert.ok(validLook(p))
    assert.equal(p.character, id)
    for (const j of jerseys)
      for (let number = 0; number < 100; number++) {
        const saved = JSON.parse(
          JSON.stringify({ ...p, kit: j.id, number, sound: false, music: true, court: 4 })
        )
        const msg = appearance(saved)
        assert.deepEqual(Object.keys(msg).sort(), ['character', 'kit', 'number'])
        const copy = JSON.parse(JSON.stringify(msg))
        assert.ok(validLook(copy))
        const style = skin(copy)
        assert.equal(style.shirt.id, j.id)
        assert.equal(style.number, number)
        keys.add(style.key)
      }
    for (let level = 0; level < 5; level++) {
      const other = opponent(level, p)
      assert.ok(validLook(other))
      assert.notEqual(other.character, id)
    }
  }
  assert.equal(keys.size, 20000)
})
test('invalid appearance messages cannot introduce markup, unknown assets or bad numbers', () => {
  const base = preset('lumi')
  for (const bad of [
    null,
    undefined,
    {},
    { character: 'lumi', number: 6 },
    ...[false, null, undefined, NaN, Infinity, -1, 100, '11', 1.125].map((number) => ({ ...base, number })),
    ...['prototype', '__proto__', '<img src=x>', '????', {}, [base.character]].flatMap((s) => [
      { ...base, character: s },
      { ...base, kit: s }
    ])
  ]) {
    assert.equal(validLook(bad), false)
    assert.equal(validLook(appearance(bad)), true)
  }
  assert.deepEqual(appearance({ court: 3 }), preset('rufus'))
  assert.deepEqual(appearance({ ...base, number: -9 }), base)
})
test('each side chooses its own outfit even when both chose the same character', () => {
  for (const host of roster)
    for (const guest of roster) {
      const a = { ...preset(host.id), kit: 'ink', number: 0 }
      const b = { ...preset(guest.id), kit: 'lemon', number: 99 }
      const first = teams(0, a, b)
      assert.deepEqual(first, [a, b])
      assert.deepEqual(teams(1, b, a), first)
      assert.deepEqual(
        teams(1, b, a).map((p) => skin(p).key),
        first.map((p) => skin(p).key)
      )
      a.number = 72
      assert.equal(first[0].number, 0)
    }
})
test('all 20 rigs build, move and dispose within court bounds without altering the simulation', () => {
  const ctx = { fillRect() {}, fillText() {}, createRadialGradient: () => ({ addColorStop() {} }) }
  globalThis.document = { createElement: () => ({ getContext: () => ctx }) }
  const g = createGame()
  const root = new Group()
  for (const [i, model] of roster.entries()) {
    const side = i % 2
    const player = athlete(root, side, preset(model.id))
    const state = structuredClone(g.players[side])
    for (const p of [
      state,
      { ...state, air: true, y: 1.1, vz: 4 },
      { ...state, dive: 0.4 },
      { ...state, air: true, y: 0.56, dive: 0.2 }
    ]) {
      const prev = { ...p }
      player.pose(p, 0.75, false, 1 / 60)
      assert.deepEqual(p, prev)
      const bounds = new Box3().setFromObject(player.anchor, true)
      for (const n of [...bounds.min.toArray(), ...bounds.max.toArray()]) assert.ok(Number.isFinite(n))
      assert.ok(bounds.max.y - p.y < 2, model.name + ' reaches too far above the court')
      assert.ok(bounds.min.y - p.y > -0.47, model.name + ' crosses the floor')
    }
    assert.equal(player.model.name, skin(preset(model.id)).key)
    dispose(player.model)
    assert.equal(root.children.length, 0)
  }
})
