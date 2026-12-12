import { skin } from './roster.js'
import { T, group, dispose } from './kit.js'
import { mascot } from './mascot.js'
import { veranda } from './veranda.js'
import { courts } from './court.js'
import { sign } from './sign.js'
const $ = (s) => document.querySelector(s)

export function lobby(scene, cam, prefs) {
  const rig = group(scene)
  rig.name = 'Courtside'
  const menu = $('#menu'),
    backdrop = $('#lobby'),
    word = $('#logo')
  const buttons = Array.from(document.querySelectorAll('#actions button'))
  if (!menu || buttons.length !== 3) return null
  const board = sign(rig, buttons)
  const mat = veranda(rig)
  const light = new T.DirectionalLight(0xfff5e7, 1.1)
  light.position.set(2.385, 1.735, 8.25)
  rig.add(light, light.target)
  let last = '',
    measure,
    host
  function layout(w, h, id) {
    mat(courts[id])
    const ar = w / h
    const phone = ar <= 0.94
    const locker = backdrop.classList.contains('locker')
    const fov = phone ? 47 : id === 0 ? 52 : 44
    const distance = phone ? 4.75 : 2.097 / Math.tan((fov * Math.PI) / 360),
      front = 3.395
    const baseline = phone ? h * 0.854 : ar < 1.45 ? h * 0.864 : h * 0.929
    const unit = (2 * distance * Math.tan((fov * Math.PI) / 360)) / h
    const rect = (el) => {
      const r = el.getBoundingClientRect()
      return {
        x: (r.left + r.width * 0.5 - w * 0.5) * unit,
        y: (r.top + r.height * 0.5) * unit,
        w: r.width * unit,
        h: r.height * unit
      }
    }
    const rows = buttons.map(rect),
      top = rect(word)
    const q = rows[1].w / 460
    const base = baseline * unit
    const center = (baseline - h / 2) * unit
    if (phone) {
      top.w = Math.min(w * 0.49, h * 0.235) * unit
      top.h = (top.w * 325) / 565
      top.x = top.w * 0.53 - w * 0.5 * unit
      top.y = top.h * 0.5 + Math.max(h * 0.014, $('#tools').getBoundingClientRect().top * 0.53) * unit
    }
    board.layout(q, base, top, rows, phone)
    const style = skin(prefs)
    const baseKit = style.id + '-' + style.shirt.id
    if (host?.key !== baseKit) {
      const next = mascot(rig, style)
      if (host) dispose(host.rig)
      host = next
      host.key = baseKit
    } else if (host.number !== style.number) host.setNumber(style.number)
    host.number = style.number
    let feet = baseline,
      scale,
      middle
    if (phone) {
      const sheet = $('#dialog .sheet')
      const edge = locker && sheet ? sheet.offsetTop - 3 : buttons[0].getBoundingClientRect().top + 2
      feet = Math.max(h * 0.21, edge)
      const from = locker
        ? Math.max(9, h * 0.022)
        : Math.max($('#wardrobe').getBoundingClientRect().bottom, top.h / unit + h * 0.024)
      scale = Math.max(0.05, Math.min((feet - from) / 856, w / 773))
      middle = 0.5 - (style.form === 'fox' || style.form === 'redpanda' ? 0.093 : 0.039)
    } else {
      scale = Math.min(h * 0.001064, w / 1537)
      middle = locker ? (ar < 1.47 ? 0.692 : 0.663) : ar < 1.52 ? 0.614 : 0.562
    }
    host.rig.visible = !phone || locker || !backdrop.classList.contains('open')

    host.rig.position.set((middle - 0.5) * w * unit, (baseline - feet) * unit, 0)
    host.rig.scale.setScalar(unit * scale)
    const hot = $('#mascotTarget')
    if (hot)
      Object.assign(hot.style, {
        left: middle * w - scale * 240 + 'px',
        top: feet - scale * 822 + 'px',
        width: scale * 520 + 'px',
        height: scale * 806 + 'px'
      })
    const yaw = (phone ? 0.52 : 1) * [-0.038, -0.294, 0.071, 0.034, -0.049, 0.019, -0.168][id]
    rig.position.set(0, 0, front)
    rig.rotation.y = yaw
    const pos = new T.Vector3(Math.sin(yaw) * distance, center, front + Math.cos(yaw) * distance)
    measure = { w, h, ar, unit, yaw, fov, pos, base, distance }
  }
  let px = 0,
    py = 0,
    cx = 0,
    cy = 0
  window.addEventListener(
    'pointermove',
    (e) => {
      if (e.pointerType !== 'mouse' || !rig.visible) return
      px = (e.clientX / innerWidth - 0.5) * 0.236
      py = (e.clientY / innerHeight - 0.5) * 0.12
    },
    { passive: true }
  )
  return {
    rig,
    update(t, dt, w, h, id, motion) {
      const opened = backdrop.classList.contains('open')
      const layoutKey = [w, h, id, backdrop.className, prefs.character, prefs.kit, prefs.number].join(':')
      if (layoutKey !== last) {
        last = layoutKey
        layout(w, h, id)
      }
      const { yaw, pos, fov, ar, distance } = measure
      const shift = motion && ar >= 0.94 && !opened
      cx += ((shift ? px : 0) - cx) * (1 - Math.exp(-dt * 5.6))
      cy += ((shift ? py : 0) - cy) * (1 - Math.exp(-dt * 5.6))
      cam.fov = fov
      cam.position.copy(pos)
      cam.position.x += cx * Math.cos(yaw)
      cam.position.z -= cx * Math.sin(yaw)
      cam.position.y -= cy
      cam.rotation.set(Math.atan(cy / distance), yaw + Math.atan(cx / distance), 0, 'YXZ')
      cam.updateProjectionMatrix()
      board.update(dt, t, motion, !opened)
      if (host?.rig.visible) host.pose(t, motion)
    }
  }
}
