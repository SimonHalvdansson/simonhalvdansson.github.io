import { group } from './kit.js'
import { start } from './model.js'
// Cumulus clusters, high enough to skim past on a launch or approach.
export function cumulus(b, root, c, animate) {
  if (c.night) return
  const sky = group(root)
  sky.name = 'Cumulus'
  const a = start(sky, b.buf.material, 431)
  for (let i = 0; i < 24; i++) {
    const t = i * 2.39996,
      d = 99 + a.r() * 28
    const cluster = a.at(Math.sin(t) * d, 12.9 + a.r() * 23, Math.cos(t) * d, t, 0.65 + a.r() * 0.9)
    for (let j = -3; j <= 3; j++) {
      const w = 1.2 + a.r() * 3.59,
        h = w * (1.06 - Math.abs(j) * 0.249),
        x = j * 3.88
      cluster.round(0xfff9ee, x, h * 0.49, (j % 2) * 2, 1.4 * w + 1.7, h, w * 1.233, 9, 5, 11)
    }
  }
  a.end()
  sky.traverse((o) => o.layers.disable(7))
  animate.push((t) => {
    sky.rotation.y = t * 0.00175
  })
}
