import { campusBlock, ventilate, glassHall } from './architecture.js'
import { path, bench, bushes, parkLamp } from './gardens.js'
import { visitor } from './crowd.js'
import { cycleRack } from './traffic.js'
import { BRICK, GLASS, PAVE, GLOW, both, HALF } from './model.js'

// The V building's south end and Vattenhallen entrance. This recessed
// court opens onto John Ericssons väg beyond the trees at Studiecentrum.
export function science(b) {
  const p = b.at(30.81, 0.016, -47.968)
  const steel = 0x253545,
    clay = 0xa4543c,
    cream = 0xffefd4
  p.plane(0xb3aa9b, 1.52, 0.041, 3.56, 23.145, 7.18, PAVE)
  const h = campusBlock(p, 20.931, 5.92, 4, { c: clay, cap: 0x3a4a56, entry: true })
  for (const s of both) {
    const t = p.at(8.533 * s, 0, 2.394)
    campusBlock(t, 4.641, 5.73, 3, { c: s === 1 ? clay : 0xb56243 })
    t.block(steel, 0, 0.207, 5.333, 4.821, 0.314, 0.14)
    ventilate(t, 0, 5.557, 1.942, 4)
    cycleRack(t, 0, 0.064, 3.988, 6, 0.03, 0.772)
    const deck = p.at(s * 4.592, 0, 4.611)
    deck.block(0x827165, 0, 0.223, 0.311, 2.759, 0.435, 1.084, PAVE)
    for (let i = -2; i <= 2; i++) bushes(deck, 0.495 * i, 0.431, 0.342, 0.416, i === -2 ? 'pink' : 'park', 3)
    parkLamp(p, s * 5.461, 0.045, 6.572, 0.911)
  }
  const ducts = p.at(-3.492, h + 0.019, 0.973)
  ducts.block(0x834635, 0, 0.623, 0, 4.068, 1.225, 2.414, BRICK)
  ducts.block(steel, 0, 1.214, 0, 4.316, 0.134, 2.638)
  ducts.pane(0x435480, 0, 0.604, 1.217, 3.216, 0.642, GLASS)
  ventilate(p, 3.684, h + 0.099, -0.11, 8)
  const entry = p.at(0, 0, 3.28)
  glassHall(entry, 0, 0, 0, 3.108, 2.319, 1.033, 0x34546a, steel)
  for (const s of both) {
    entry.block(steel, s * 1.94, 1.252, 1.688, 0.127, 2.504, 0.127)
    entry.beam(steel, [s * 1.944, 1.803, 1.677], [s * 1.944, 2.366, 1.083], 0.087)
    entry.block(cream, s * 0.18, 1.083, 0.575, 0.056, 0.639, 0.128)
    entry.block(steel, s * 1.918, 2.68, 1.783, 0.072, 0.66, 0.091)
  }
  entry.block(steel, 0, 2.43, 0.926, 4.941, 0.18, 2.457)
  entry.block(0xffd28e, 0, 2.336, 1.898, 4.433, 0.043, 0.141, GLOW)
  entry.block(0x111f34, 0, 3.128, 1.772, 5.574, 0.726, 0.221)
  entry.sign('S C I E N C E   C E N T E R', 0, 3.143, 1.902, 5.266, 0.463)
  const lettering = entry.sign(
    'V A T T E N H A L L E N',
    3.529,
    3.284,
    -0.019,
    3.715,
    0.542,
    '#fffbea',
    '#14213f'
  )
  lettering.rotation.z = -HALF
  entry.block(0x14213f, 3.53, 3.284, -0.17, 0.601, 3.818, 0.242)
  const badge = entry.at(0, 4.521, 1.778)
  badge.arch(0x09162e, 0, 0, 0, 0.933, 0.159, 0.217, 30)
  for (const j of both) badge.block(steel, 0.398 * j, -0.966, 0, 0.076, 0.567, 0.086)
  badge.tri(0x80dbed, [-0.774, -0.537, 0.037], [-0.067, 0.925, 0.037], [-0.034, -0.117, 0.036], GLOW)
  badge.tri(cream, [-0.021, -0.112, 0.039], [0.048, 0.647, 0.039], [0.796, -0.481, 0.039])
  badge.beam(0xefefe4, [-0.721, -0.457, 0.061], [0.691, -0.459, 0.061], 0.097)
  path(
    b,
    [
      [19.642, -42.037],
      [23.997, -41.834],
      [29.488, -41.623],
      [37.174, -41.419],
      [44.293, -41.439]
    ],
    1.721,
    0.091
  )
  bench(b, 43.09, 0, -43.076)
  visitor(p, -1.44, 0.084, 5.755, 1.041, 1, 0x8e2343, 0.941, { pack: true })
  visitor(p, -0.3, 0.082, 6.12, -1.616, 0, 0x318dbb, 0.897)
  visitor(p, 1.277, 0.064, 4.493, 3.238, 2, 0xee622a, 0.938, { pack: true })
}
