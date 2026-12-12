// Secondary motion and silhouettes are particularly visible from the
// follow camera. Both rigs use the same local units for tails and wings.
import { group } from './kit.js'
import { sweep, bead, pile, tint, sew } from './plush.js'
const smooth = (v, a, b) => Math.min(1, Math.max(0, (v - a) / (b - a)))
export function tail(root, a) {
  const bush = group(root)
  const { form, fur, shade, chin, mark } = a
  const ringed = ['redpanda', 'tiger'].includes(form)
  const narrow = ['tiger', 'cat', 'dragon', 'axolotl'].includes(form)
  const fluffy = ['fox', 'redpanda'].includes(form)
  if (fluffy || narrow) {
    const path = fluffy
      ? [
          [0, 0, 0, 28],
          [92, 5, -51, 56],
          [167, 30, -69, 85],
          [225, 78, -71, 90],
          [282, 133, -65, 70],
          [332, 153, -59, 43],
          [375, 137, -57, 0.41]
        ]
      : form === 'dragon' || form === 'axolotl'
        ? [
            [0, 0, 0, 55],
            [86, 6, -56, 68],
            [171, 19, -79, 53],
            [246, 59, -81, 47],
            [301, 122, -91, 23],
            [312, 173, -86, 0.4]
          ]
        : [
            [0, 0, 0, 29],
            [116, 13, -90, 24],
            [210, 44, -108, 23],
            [241, 125, -104, 23],
            [274, 190, -106, 21],
            [332, 176, -88, 22],
            [343, 153, -81, 18],
            [341, 144, -78, 0.41]
          ]
    const coat = sweep(
      bush,
      a.fluffy ? 'fur' : 'silk',
      (u, v) => {
        if (ringed) return Math.cos(Math.PI * 10 * v) < -0.16 ? mark : fur
        if (form === 'dragon' || form === 'axolotl') return tint(shade, fur, Math.sin(v * Math.PI))
        const edge = (fluffy ? 0.61 : 0.73) + 0.044 * Math.cos(11 * u) + 0.024 * Math.sin(21 * u)
        return v > edge
          ? tint(0xffdfcc, chin, smooth(v, 0.57, 0.76))
          : tint(shade, fur, smooth(v, 0.08, 0.49))
      },
      path,
      { n: fluffy ? 77 : 32, m: 76, tex: 476 }
    )
    if (a.fluffy)
      pile(coat, fluffy ? 8967 : 3134, 28, (p) => [
        1,
        0.12 + Math.sin(p.x * 0.012) * 0.53,
        0,
        fluffy ? 12.42 : 7.36,
        1.82
      ])
    if (form === 'dragon' || form === 'axolotl') {
      for (const [i, [x, y, z, r]] of path.entries()) {
        if (i === 0 || i === path.length - 1) continue
        const o = bead(bush, 'silk', form === 'dragon' ? chin : mark, x - 14, y + r * 0.76, z, 20, 31, 13)
        o.rotation.z = 0.28 - i * 0.17
      }
    }
  } else if (['panda', 'bear', 'moose', 'hare'].includes(form)) {
    const puff = bead(bush, 'fur', form === 'panda' ? mark : chin, 28, 14, -47, 53, 50, 54, 29)
    pile(puff, 3300, 11, () => [0.08, 0.34, 1, 10])
  }
  sew(bush)
  return bush
}

export function backpack(root, a) {
  const base = group(root)
  if (a.form === 'bee' || a.form === 'dragon') {
    for (const side of [-1, 1]) {
      const dragon = a.form === 'dragon'
      const wing = group(base, side * 72, 17, -13)
      for (let j = 0; j < 2; j++) {
        const fin = group(wing)
        fin.rotation.z = side * (j === 0 ? -0.86 : -1.69)
        const w = j === 0 ? 47 : 36,
          h = j === 0 ? 101 : 70
        bead(fin, 'silk', dragon ? 0xbf2d32 : 0x89d3e3, 0, h * 0.75, -9, w, h, 16, 26)
        for (const s of [-1, 1]) {
          bead(
            fin,
            'silk',
            dragon ? 0xff912e : 0xd9f9ff,
            0,
            h * 0.85,
            -9 + s * 6,
            w * 0.86,
            h * 0.833,
            12,
            25
          )
          bead(fin, 'plain', dragon ? 0xffbb37 : 0xf0ffff, 0, h * 0.83, -9 + s * 16, 4, h * 0.8, 3, 15)
        }
      }
    }
  } else if (a.hard) {
    // Two seam-banded oxygen tanks at the sides of the number.
    for (const s of [-1, 1]) {
      const tank = group(base, 86 * s, -3, 18)
      bead(tank, 'silk', 0xd5ecff, 0, 0, 0, 19, 68, 25)
      for (const i of [-1, 1]) bead(tank, 'plain', a.shirt.base, 0, 36 * i, 0, 20, 9, 26)
    }
  }
  sew(base)
  return base
}
