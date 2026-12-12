import { T, TAU, mesh, flat, canvasTexture } from './kit.js'
import { rng, clamp } from './sim.js'

// Local lit paving and snow fade into the terrain. Contact shadows
// stay baked into this layer even on devices with dynamic shadows off.
export function ground(parent, c, trees) {
  if (c.water) return
  const rand = rng(82941),
    isRoof = c.id === 'bcg',
    snow = c.id === 'ntnu'
  const size = 56,
    px = 1536
  const tex = canvasTexture(px, px, (g, w, h) => {
    g.translate(w / 2, h / 2)
    g.scale(w / size, h / size)
    g.fillStyle = isRoof ? '#243945' : snow ? '#c0cff3' : '#8bae43'
    g.fillRect(-28, -28, 56, 56)
    function stain(x, z, a, b, rgb, alpha = 1) {
      g.save()
      g.translate(x, z)
      g.scale(a, b)
      const grad = g.createRadialGradient(0, 0, 0, 0, 0, 1)
      grad.addColorStop(0, 'rgba(' + rgb + ',' + alpha + ')')
      grad.addColorStop(1, 'rgba(' + rgb + ',0)')
      g.fillStyle = grad
      g.fillRect(-1, -1, 2, 2)
      g.restore()
    }
    if (isRoof) {
      for (let j = -15; j < 15; j++)
        for (let k = -17; k < 17; k++) {
          g.fillStyle = ['#505160', '#505261', '#514f5c', '#595562'][(rand() * 4) | 0]
          g.fillRect(k * 1.25 + 0.012, j * 1.25 + 0.012, 1.228, 1.228)
        }
      for (const diff of [0, 0.17]) {
        g.strokeStyle = '#b69a79'
        g.lineWidth = 0.049
        g.strokeRect(-9 - diff, -11 - diff, 18 + 2 * diff, 22 + 2 * diff)
      }
      for (const side of [-1, 1]) {
        for (let j = -2; j <= 2; j++) {
          stain(j * 8, side * 13.79, 4.6, 4, '255,183,92', 0.62)
          stain(j * 8, side * 13.83, 2.3, 2.15, '255,210,127', 0.45)
          stain(10.65 * side, j * 5, 1.83, 1.32, '1,12,28', 0.84)
        }
      }
    } else {
      for (let i = 0; i < 420; i++) {
        const x = (rand() - 0.5) * 48,
          y = (rand() - 0.5) * 48
        stain(
          x,
          y,
          rand() * 3 + 0.2,
          rand() * 3 + 0.25,
          snow ? '253,255,255' : i % 2 ? '242,219,100' : '62,117,40',
          snow ? 0.39 : 0.26
        )
      }
      if (!snow) {
        g.strokeStyle = '#c8aa7c'
        g.lineWidth = 1.98
        g.lineJoin = 'round'
        g.strokeRect(-10, -12.85, 20, 25.7)
        for (const side of [-1, 1])
          for (let j = -2; j < 3; j++) {
            g.fillStyle = '#ffffff73'
            g.fillRect(side * 10 - 0.53, 2 * j + 0.14, 1.06, 0.12)
          }
        for (let j = 0; j < 1800; j++) {
          const x = (10 + rand() * 10) * (j % 2 ? -1 : 1),
            y = (rand() - 0.5) * 38
          g.fillStyle = ['#c14422', '#fb9121', '#ffcb2c', '#ca6d1e'][j % 4]
          g.beginPath()
          g.ellipse(x, y, 0.072, 0.115, rand() * 6, 0, TAU)
          g.fill()
        }
      }
      for (const [x, z, s] of trees) stain(x, z, 2.3 * s, 1.78 * s, '14,34,69', snow ? 0.36 : 0.53)
      if (snow) {
        for (const d of [-1, 1])
          for (let j = -2; j <= 2; j++) {
            stain(10.15 * d, j * 5.8 - 0.4, 3.07, 2.96, '255,203,122', 0.62)
            stain(10.15 * d, j * 5.8 - 0.4, 0.61, 0.55, '28,47,103', 0.39)
          }
        for (const side of [-1, 1]) {
          stain(side * 7, -12, 1.15, 1, '33,17,85', 0.55)
          for (let k = 0; k < 18; k++) {
            const x = side * (8.81 + 0.49 * Math.cos(k * 0.36) + 0.35 * (k % 2)),
              z = -10.6 + 0.58 * k
            g.fillStyle = '#778bb852'
            g.beginPath()
            g.ellipse(x, z, 0.109, 0.18, 0.25 * Math.sin(k * 0.45), 0, TAU)
            g.fill()
          }
        }
      } else {
        for (const side of [-1, 1]) {
          stain(side * 7, -13, 3.6, 1, '62,44,33', 0.58)
          stain(side * 11.37, -14, 1.13, 1.36, '62,44,33', 0.55)
          stain(side * 4, -12.55, 1.8, 0.49, '62,44,33', 0.53)
        }
      }
    }
    g.shadowColor = '#001134bc'
    g.shadowBlur = 36
    g.shadowOffsetY = 7
    g.fillStyle = '#233348'
    g.fillRect(-7.69, -9.58, 15.38, 19.16)
  })
  const shape = new T.PlaneGeometry(size, size, 48, 48).rotateX(-Math.PI / 2)
  const coords = shape.getAttribute('position'),
    colors = []
  for (let i = 0; i < coords.count; i++) {
    const x = coords.getX(i),
      z = coords.getZ(i)
    const edge = isRoof ? Math.max(Math.abs(x), Math.abs(z)) : Math.hypot(x, z)
    const k = isRoof
      ? clamp(Math.max(Math.abs(x) - 17, Math.abs(z) - 13.52) / 0.49, 0, 1)
      : clamp((edge - 16) / 10, 0, 1)
    colors.push(1, 1, 1, 1 - k * k * (3 - 2 * k))
  }
  shape.setAttribute('color', new T.Float32BufferAttribute(colors, 4))
  const ground = mesh(
    parent,
    shape,
    flat(0xffffff, { map: tex, vertexColors: true, transparent: true, depthWrite: false }),
    0,
    -0.599,
    0
  )
  ground.renderOrder = -20
}
