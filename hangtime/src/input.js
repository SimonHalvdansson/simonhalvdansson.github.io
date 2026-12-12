import { side, empty, clamp } from './sim.js'

const moveKeys = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown']
const $ = (q) => document.querySelector(q)
export class Input {
  constructor({ playing, pause, back, unlock, skip, reset, explorer = {} }) {
    this.keys = new Set()
    this.explorer = explorer
    this.panX = this.panY = 0
    this.look = { x: 0, y: 0, zoom: 0 }
    this.playing = playing
    this.unlock = unlock
    this.pad = empty()
    this.stick = empty()
    this.padKeys = []
    this.lastNav = 0
    this.turn = this.aim = this.steer = 0
    this.lookPointer = null
    this.lastTap = -1e3
    this.pause = pause
    this.back = back
    this.skip = skip
    this.resetBall = reset
    window.addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      document.body.classList.remove('pad')
      unlock()
      if (explorer.locked) {
        if (['Enter', 'Space', 'Escape'].includes(e.code)) {
          e.preventDefault()
          if (!e.repeat) skip()
        }
        return
      }
      if (!$('#tour').hidden) {
        if (e.code === 'KeyV') {
          if (!e.repeat) $('#viewToggle').click()
          e.preventDefault()
          return
        }
        if (explorer.active) {
          if (e.code === 'BracketLeft' || e.code === 'BracketRight') {
            if (!e.repeat) explorer.jump(e.code === 'BracketRight' ? 1 : -1)
            e.preventDefault()
            return
          }
          if (e.code === 'KeyH' || (e.code === 'Escape' && explorer.clean)) {
            if (!e.repeat) explorer.hide(!explorer.clean)
            e.preventDefault()
            return
          }
          if ([...moveKeys, 'KeyQ', 'KeyE', 'Equal', 'Minus', 'KeyR'].includes(e.code)) {
            e.preventDefault()
            this.keys.add(e.code)
            if (e.code === 'KeyR' && !e.repeat) explorer.reset()
            return
          }
        }
      }
      if (e.code === 'Escape') {
        if (!e.repeat) playing() ? pause() : back()
        return
      }
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return
      if (playing()) {
        if (
          !moveKeys.includes(e.code) &&
          ![
            'Space',
            'KeyX',
            'KeyQ',
            'KeyE',
            'KeyC',
            'ShiftLeft',
            'ShiftRight',
            'KeyP',
            'KeyR',
            'Enter'
          ].includes(e.code)
        )
          return
        e.preventDefault()
        if (e.repeat) return
        this.keys.add(e.code)
        if (e.code === 'Space' && !skip()) this.jump = true
        if (e.key === 'Shift' || e.code === 'KeyX') this.dive = true
        if (e.code === 'KeyC') this.aim = 0
        if (e.code === 'KeyP') pause()
        if (e.code === 'Enter') skip()
        if (e.code === 'KeyR') reset()
      } else if (!$('#tour').hidden && ['ArrowLeft', 'ArrowRight', 'KeyD', 'KeyA'].includes(e.code)) {
        e.preventDefault()
        if (!e.repeat) $('#' + (['ArrowLeft', 'KeyA'].includes(e.code) ? 'tourprev' : 'tournext')).click()
      } else if (moveKeys.includes(e.code)) {
        e.preventDefault()
        this.navigate(
          ['KeyA', 'ArrowLeft'].includes(e.code) ? -1 : ['KeyD', 'ArrowRight'].includes(e.code) ? 1 : 0,
          ['KeyW', 'ArrowUp'].includes(e.code) ? -1 : ['KeyS', 'ArrowDown'].includes(e.code) ? 1 : 0
        )
      } else if (
        (e.code === 'Enter' || e.code === 'Space') &&
        !e.repeat &&
        document.activeElement === document.body
      ) {
        e.preventDefault()
        this.first()?.click()
      }
    })
    window.addEventListener('keyup', (e) => this.keys.delete(e.code))
    window.addEventListener('blur', () => this.clear())
    window.addEventListener(
      'pointerdown',
      (e) => {
        if (e.pointerType === 'touch') document.body.classList.add('touch')
        document.body.classList.remove('pad')
        unlock()
      },
      { passive: true }
    )
    for (const [id, attr] of [
      ['jump', 'jump'],
      ['dive', 'dive']
    ]) {
      const b = $('#' + id)
      b.addEventListener('pointerdown', (e) => {
        e.preventDefault()
        b.setPointerCapture(e.pointerId)
        b.classList.add('pressed')
        if (!skip()) this[attr] = true
      })
      b.addEventListener('lostpointercapture', () => b.classList.remove('pressed'))
    }
    const field = $('#play')
    field.addEventListener('pointerdown', (e) => {
      if (!playing() || this.lookPointer != null || e.target.closest('button,#zone') || e.button !== 0) return
      if (e.pointerType === 'touch' && e.clientX < innerWidth * 0.53) return
      this.lookPointer = e.pointerId
      this.lookX = e.clientX
      this.lookStart = this.aim
      field.setPointerCapture(e.pointerId)
    })
    field.addEventListener('pointermove', (e) => {
      if (e.pointerId === this.lookPointer)
        this.aim = this.lookStart + ((e.clientX - this.lookX) / innerWidth) * 1.92
    })
    field.addEventListener('lostpointercapture', (e) => {
      if (e.pointerId === this.lookPointer) {
        this.lookPointer = null
        if (Math.abs(this.aim - this.lookStart) < 0.026) {
          if (e.timeStamp - this.lastTap < 340) this.aim = 0
          this.lastTap = e.timeStamp
        }
      }
    })
    const zone = $('#zone'),
      stick = $('#stick')
    const update = (e) => {
      let dx = e.clientX - this.left,
        dz = e.clientY - this.top,
        lim = stick.clientWidth * 0.335
      const norm = Math.max(1, lim, Math.hypot(dx, dz))
      this.stick = { x: dx / norm, z: dz / norm }
      $('#thumb').style.transform = 'translate(' + this.stick.x * lim + 'px,' + this.stick.z * lim + 'px)'
    }
    zone.addEventListener('pointerdown', (e) => {
      if (this.pointer != null) return
      e.preventDefault()
      zone.setPointerCapture(e.pointerId)
      this.pointer = e.pointerId
      this.left = e.clientX
      this.top = e.clientY
      stick.style.left = this.left + 'px'
      stick.style.top = this.top + 'px'
      stick.classList.add('active')
      update(e)
    })
    zone.addEventListener('pointermove', (e) => {
      if (e.pointerId === this.pointer) update(e)
    })
    zone.addEventListener('lostpointercapture', (e) => {
      if (e.pointerId === this.pointer) this.resetStick()
    })
  }
  resetStick() {
    this.pointer = null
    this.stick = empty()
    $('#thumb').style.transform = ''
    $('#stick').removeAttribute('style')
    $('#stick').classList.remove('active')
  }
  view(dt) {
    const k = Number(this.keys.has('KeyQ')) - Number(this.keys.has('KeyE'))
    const cap = innerWidth < innerHeight ? 0.32 : 0.64
    this.aim = clamp(this.aim + (k - this.steer) * dt * 1.65, -cap, cap)
    this.turn += (this.aim - this.turn) * (1 - Math.exp(-dt * 16))
    if (Math.abs(this.turn) < 0.0001) this.turn = 0
    return this.turn
  }
  clear() {
    this.lookPointer = null
    this.steer = 0
    this.keys.clear()
    this.jump = this.dive = false
    this.resetStick()
  }
  choices() {
    return [...document.querySelectorAll('button,input,textarea')].filter(
      (x) => !x.disabled && x.offsetWidth && x.offsetHeight && !x.closest('[inert]') && !x.closest('#touch')
    )
  }
  first() {
    const list = this.choices()
    return list.find((e) => e.hasAttribute('data-primary')) || list[0]
  }
  navigate(dx, dz) {
    const list = this.choices()
    const f = document.activeElement
    if (!list.includes(f)) {
      this.first()?.focus()
      return
    }
    const rect = f.getBoundingClientRect()
    let best = Infinity,
      choice
    for (const b of list) {
      if (b === f) continue
      const v = b.getBoundingClientRect(),
        x = v.x - rect.x + (v.width - rect.width) * 0.5,
        y = v.y - rect.y + (v.height - rect.height) * 0.5
      const forward = x * dx + y * dz,
        distance = Math.hypot(x, y)
      if (forward < Math.max(5, distance * 0.35)) continue
      const cost = distance + Math.abs(dz * x - dx * y) * 1.8
      if (cost < best) {
        choice = b
        best = cost
      }
    }
    choice?.focus()
  }
  poll(now) {
    let dev
    try {
      dev = Array.from(navigator.getGamepads?.() || []).find(
        (g) => g && g.connected && g.buttons.length >= 10
      )
    } catch {}
    this.panX = this.panY = 0
    this.look.x = this.look.y = this.look.zoom = 0
    if (!dev) {
      this.steer = 0
      if (this.padKeys.length) document.body.classList.remove('pad')
      this.pad = empty()
      this.padKeys = []
      return
    }
    const press = dev.buttons.map((b) => b.pressed),
      tap = (k) => press[k] && !this.padKeys[k]
    const isPad =
      press.some(Boolean) || Math.hypot(dev.axes[0], dev.axes[1]) > 0.25 || Math.abs(dev.axes[2] || 0) > 0.25
    if (isPad) {
      this.unlock()
      document.body.classList.add('pad')
    }
    const x = dev.axes[0] || 0,
      z = dev.axes[1] || 0,
      mag = Math.hypot(x, z)
    const gain = mag > 0.16 ? Math.min(1, (mag - 0.16) / 0.72) / mag : 0
    const dx = +!!press[15] - !!press[14],
      dz = +!!press[13] - !!press[12]
    const input = { x: dx || x * gain, z: dz || z * gain }
    this.pad = input
    if (this.explorer.locked) {
      if (tap(0) || tap(1) || tap(9)) this.skip()
    } else if (this.playing()) {
      const right = dev.axes[2] || 0
      this.steer = Math.sign(right) * clamp((Math.abs(right) - 0.19) / 0.81, 0, 1)
      if (tap(11)) this.aim = 0
      if (tap(9)) this.pause()
      if (tap(0) && !this.skip()) this.jump = true
      if (tap(2) || tap(1) || tap(5)) this.dive = true
      if (tap(3)) this.resetBall()
    } else {
      if (!$('#tour').hidden && this.explorer.active && !this.explorer.locked) {
        const dead = (v) => Math.sign(v) * clamp((Math.abs(v) - 0.16) / 0.84, 0, 1)
        this.look.x = dead(dev.axes[2] || 0)
        this.look.y = dead(dev.axes[3] || 0)
        this.look.zoom = (dev.buttons[6]?.value || 0) - (dev.buttons[7]?.value || 0)
        this.panX = x * gain
        this.panY = z * gain
        input.x = dx
        input.z = dz
      }
      if (this.explorer.active && (tap(14) || tap(15))) {
        this.explorer.jump(tap(14) ? -1 : 1)
      } else if (this.explorer.clean) {
        if (tap(0) || tap(1) || tap(9) || tap(3)) this.explorer.hide(false)
      } else if (!$('#tour').hidden && tap(3)) $('#viewToggle').click()
      else if (this.explorer.active && tap(2)) this.explorer.reset()
      else if (tap(1) || tap(9)) this.back()
      else if (tap(0)) {
        const el = document.activeElement
        if (this.choices().includes(el)) el.click()
        else this.first()?.click()
      } else if (!$('#tour').hidden && (tap(4) || tap(5) || tap(14) || tap(15))) {
        $('#' + (tap(4) || tap(14) ? 'tourprev' : 'tournext')).click()
      } else if ((tap(4) || tap(5)) && $('#dialog').hidden && !$('#lobby').hidden)
        $('#' + (tap(4) ? 'prev' : 'next'))?.click()
      else if (Math.abs(input.x) > 0.55 || Math.abs(input.z) > 0.55) {
        if (now > this.lastNav) {
          if (Math.abs(input.x) > Math.abs(input.z)) this.navigate(Math.sign(input.x), 0)
          else this.navigate(0, Math.sign(input.z))
          this.lastNav = now + 215
        }
      } else this.lastNav = 0
    }
    this.padKeys = press
  }
  take(i) {
    const held = (a, b) => Number(this.keys.has(a) || this.keys.has(b))
    let x = held('KeyD', 'ArrowRight') - held('KeyA', 'ArrowLeft')
    let z = held('KeyS', 'ArrowDown') - held('KeyW', 'ArrowUp')
    if (!x && !z) ({ x, z } = this.pointer == null ? this.pad : this.stick)
    const ca = Math.cos(this.turn) * side(i),
      sa = Math.sin(this.turn) * side(i)
    const data = { x: x * ca + z * sa, z: z * ca - x * sa, jump: !!this.jump, dive: !!this.dive }
    this.jump = this.dive = false
    return data
  }
}
