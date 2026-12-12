import { T, flat, mesh } from './kit.js'
import { L, W } from './sim.js'

// One column of a short-time spectrum every 1/24 s. The same texture wraps
// both aprons, showing the last eight seconds of synthesized game audio.
export function spectrogram(root) {
  const width = 192,
    height = 36
  const pixels = new Uint8Array(width * height * 4)
  const texture = new T.DataTexture(pixels, width, height, T.RGBAFormat)
  texture.magFilter = T.LinearFilter
  texture.minFilter = T.LinearFilter
  texture.colorSpace = T.SRGBColorSpace
  const material = flat(0xffffff, { map: texture })
  for (const s of [-1, 1]) {
    const strip = mesh(root, new T.PlaneGeometry(2 * L, 0.75), material, s * (W + 0.526), 0.578, 0)
    strip.rotation.order = 'YXZ'
    strip.rotation.set(-Math.PI * 0.5, s * Math.PI * 0.5, 0)
    const end = mesh(root, new T.PlaneGeometry(2 * W, 0.78), material, 0, 0.579, s * (L + 0.535))
    end.rotation.order = 'YXZ'
    end.rotation.set(-Math.PI * 0.5, s > 0 ? 0 : Math.PI, 0)
  }
  const stops = [
    [25, 13, 65],
    [54, 33, 127],
    [111, 39, 215],
    [247, 67, 173],
    [255, 164, 93],
    [104, 255, 254]
  ]
  const palette = Array.from({ length: 256 }, (_, i) => {
    const v = Math.min(4.999, (i * 5) / 255),
      j = Math.floor(v)
    return [...stops[j].map((x, k) => Math.round(x + (stops[j + 1][k] - x) * (v - j))), 255]
  })
  for (let i = 0; i < pixels.length; i += 4) pixels.set(palette[0], i)
  texture.needsUpdate = true
  let written = -1
  return (t, energy, bins) => {
    const col = Math.floor(t * 24)
    if (col === written || !bins) return
    written = col
    for (let y = 0; y < height; y++) {
      const row = y * width * 4
      pixels.copyWithin(row, row + 4, row + width * 4)
      const index = (Math.pow(2, (5.8 * y) / (height - 1)) - 1) * 1.76
      const k = Math.floor(index)
      const mag = bins[k] + (index - k) * (bins[k + 1] - bins[k])
      pixels.set(palette[Math.min(255, Math.floor(mag * 1.05))], row + (width - 1) * 4)
    }
    texture.needsUpdate = true
  }
}
