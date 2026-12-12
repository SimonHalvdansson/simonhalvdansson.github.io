import test from 'node:test'
import assert from 'node:assert/strict'
import { Input } from '../src/input.js'

function fixture(playing = true, explorer = {}) {
  class Element {
    constructor(x = 0, y = 0) {
      this.x = x
      this.y = y
      this.offsetWidth = this.offsetHeight = this.clientWidth = 100
      this.clicked = 0
      this.style = {}
      this.hidden = false
      this.handlers = {}
      this.classList = { add: () => {}, remove: () => {} }
    }
    closest() {
      return null
    }
    hasAttribute(k) {
      return k === 'data-primary' && this.main
    }
    focus() {
      document.activeElement = this
    }
    click() {
      this.clicked++
    }
    addEventListener(name, fn) {
      this.handlers[name] = fn
    }
    send(name, attrs = {}) {
      this.handlers[name]({ target: this, preventDefault() {}, ...attrs })
    }
    removeAttribute() {}
    setPointerCapture(id) {
      this.pointer = id
    }
    getBoundingClientRect() {
      return { x: this.x, y: this.y, width: 140, height: 42 }
    }
  }
  const el = Object.fromEntries(
    [
      'body',
      'jump',
      'dive',
      'zone',
      'thumb',
      'stick',
      'play',
      'dialog',
      'lobby',
      'next',
      'prev',
      'tour',
      'viewToggle',
      'tourprev',
      'tournext'
    ].map((k) => [k, new Element()])
  )
  const a = new Element(25, 25),
    b = new Element(25, 115)
  a.main = true
  el.dialog.hidden = el.tour.hidden = true
  globalThis.innerWidth = 1080
  globalThis.innerHeight = 720
  globalThis.window = new Element()
  globalThis.document = {
    body: el.body,
    activeElement: el.body,
    querySelector: (q) => el[q.slice(1)],
    querySelectorAll: () => [a, b]
  }
  const pad = {
    connected: true,
    axes: [0, 0, 0, 0],
    buttons: Array.from({ length: 17 }, () => ({ pressed: false }))
  }
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { getGamepads: () => [null, pad] }
  })
  const seen = { pause: 0, reset: 0, back: 0, playing, skip: false, skips: 0 }
  const input = new Input({
    playing: () => seen.playing,
    explorer,
    skip: () => {
      seen.skips++
      return seen.skip
    },
    unlock() {},
    back: () => seen.back++,
    pause: () => seen.pause++,
    reset: () => seen.reset++
  })
  let t = 0
  function poll(...pressed) {
    pad.buttons.forEach((b, i) => (b.pressed = pressed.includes(i)))
    input.poll((t += 17))
  }
  return { input, pad, seen, poll, a, b, el }
}
test('the Xbox left stick, D-pad and action taps work on both sides', () => {
  const { input, pad, seen, poll } = fixture()
  pad.axes = [0.1, 0.1, 0, 0]
  poll()
  assert.equal(Math.hypot(input.take(0).x, input.take(0).z), 0)
  pad.axes = [0.8, -0.8, 0, 0]
  poll(0)
  const u = input.take(0)
  assert.ok(u.jump && u.z < 0 && u.x > 0)
  assert.ok(Math.abs(Math.hypot(u.x, u.z) - 1) < 1e-6)
  poll(0)
  assert.equal(input.take(0).jump, false)
  pad.axes = [0, 0, 0, 0]
  poll(15, 12, 2)
  const v = input.take(1)
  assert.ok(v.dive && v.x === -1 && v.z === 1)
  poll(1)
  assert.ok(input.take(0).dive)
  poll(3)
  assert.equal(seen.reset, 1)
  poll(9)
  assert.equal(seen.pause, 1)
  poll()
  seen.skip = true
  poll(0)
  assert.equal(input.take(0).jump, false)
})
test('the Xbox right stick turns the camera and pressing it recenters movement', () => {
  const { input, pad, poll } = fixture()
  pad.axes = [0, -1, 1, 0]
  poll()
  input.view(0.5)
  const right = input.take(0)
  assert.ok(right.x > 0.5 && right.z < 0)
  pad.axes[2] = 0
  poll(11)
  input.view(1)
  const center = input.take(0)
  assert.ok(center.x === 0 && center.z === -1)
  pad.connected = false
  poll()
  assert.ok(input.take(0).z === 0)
})
test('controller navigation selects primary, moves focus, blocks shoulder input behind a dialog', () => {
  const { input, el, poll, seen, a, b } = fixture(false)
  poll(0)
  assert.equal(a.clicked, 1)
  poll(13)
  assert.equal(document.activeElement, a)
  poll()
  poll(13)
  assert.equal(document.activeElement, b)
  poll(0)
  assert.equal(b.clicked, 1)
  poll(1)
  assert.equal(seen.back, 1)
  poll(5)
  assert.equal(el.next.clicked, 1)
  el.dialog.hidden = false
  poll()
  poll(5)
  assert.equal(el.next.clicked, 1)
  el.tour.hidden = false
  poll(14)
  assert.equal(el.tourprev.clicked, 1)
})
test('separate pointers can move, jump and dive without stealing the stick', () => {
  const { input, el } = fixture()
  el.zone.send('pointerdown', { pointerId: 1, clientX: 20, clientY: 60 })
  el.zone.send('pointermove', { pointerId: 1, clientX: 20, clientY: 10 })
  el.jump.send('pointerdown', { pointerId: 2 })
  let u = input.take(0)
  assert.ok(u.jump && u.z === -1 && !u.dive)
  el.dive.send('pointerdown', { pointerId: 3 })
  el.zone.send('lostpointercapture', { pointerId: 2 })
  u = input.take(0)
  assert.ok(u.z === -1 && !u.jump && u.dive)
  el.zone.send('lostpointercapture', { pointerId: 1 })
  assert.equal(input.take(0).z, 0)
  el.play.send('pointerdown', { pointerId: 5, pointerType: 'touch', button: 0, clientX: 950 })
  el.play.send('pointermove', { pointerId: 5, clientX: 800 })
  input.view(0.2)
  assert.ok(input.turn < 0)
})
test('keyboard holds clear on focus loss and never hijack text fields', () => {
  const { input } = fixture()
  window.send('keydown', { code: 'KeyW' })
  window.send('keydown', { code: 'Space' })
  assert.equal(input.take(0).jump, true)
  assert.equal(input.take(0).z, -1)
  window.send('blur')
  assert.equal(input.take(0).z, 0)
  window.send('keydown', { code: 'KeyD', target: { tagName: 'INPUT' } })
  assert.equal(input.take(0).x, 0)
})

test('tour sticks, analog triggers and viewpoint buttons stay independent of player controls', () => {
  const jumps = []
  let resets = 0
  const explorer = {
    active: true,
    jump: (d) => jumps.push(d),
    reset: () => resets++,
    hide(on) {
      this.clean = on
    }
  }
  const { input, pad, poll, el, seen } = fixture(false, explorer)
  el.tour.hidden = false
  pad.axes = [-0.9, 0.04, 0.74, -0.66]
  pad.buttons[7].value = 0.71
  poll()
  assert.ok(input.look.x > 0.5 && input.look.y < -0.4 && input.panX < -0.9)
  assert.equal(input.look.zoom, -0.71)
  poll(14)
  poll(14)
  poll(15)
  assert.deepEqual(jumps, [-1, 1])
  assert.equal(el.tourprev.clicked + el.tournext.clicked, 0)
  poll(4)
  poll(5)
  assert.equal(el.tourprev.clicked, 1)
  assert.equal(el.tournext.clicked, 1)
  poll(2)
  poll(3)
  assert.equal(resets, 1)
  assert.equal(el.viewToggle.clicked, 1)
  window.send('keydown', { code: 'KeyH' })
  assert.ok(explorer.clean)
  poll(1)
  assert.equal(seen.back, 0)
  assert.equal(explorer.clean, false)
  window.send('keydown', { code: 'BracketLeft' })
  window.send('keydown', { code: 'BracketRight' })
  assert.deepEqual(jumps, [-1, 1, -1, 1])
  window.send('keydown', { code: 'KeyV' })
  assert.equal(el.viewToggle.clicked, 2)
  pad.connected = false
  poll()
  assert.equal(input.panX, 0)
  assert.deepEqual(input.look, { x: 0, y: 0, zoom: 0 })
})
test('in flight, keyboard and controller can only skip, once per press', () => {
  const explorer = { active: true, locked: true, jump: () => assert.fail('changed view in flight') }
  const { el, poll, seen, input, a } = fixture(false, explorer)
  el.tour.hidden = false
  poll(5, 15)
  poll(0)
  poll(0)
  poll(1)
  poll(9)
  assert.equal(seen.skips, 3)
  assert.equal(el.tournext.clicked + seen.back + a.clicked, 0)
  window.send('keydown', { code: 'Space' })
  window.send('keydown', { code: 'Space', repeat: true })
  window.send('keydown', { code: 'Escape' })
  window.send('keydown', { code: 'BracketRight' })
  window.send('keydown', { code: 'ArrowRight' })
  assert.equal(seen.skips, 5)
  assert.equal(input.keys.size, 0)
  assert.equal(input.take(0).jump, false)
})
