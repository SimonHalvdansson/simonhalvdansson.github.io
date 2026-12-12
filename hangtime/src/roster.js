// Only these stable roster and kit IDs, plus a jersey number, are shared
// over a room connection. All models and materials come from this build.
export const jerseys = [
  ['lagoon', 'Lagoon', 0x079fa9, 0x035e74, 0x23d3d3],
  ['scarlet', 'Scarlet', 0xef344b, 0x911e43, 0xff7861],
  ['violet', 'Violet', 0x864ce3, 0x433092, 0xc287ff],
  ['blue', 'Cobalt', 0x3576ec, 0x153393, 0x58c6ff],
  ['lemon', 'Lemon', 0xffc81d, 0xe08709, 0xffff83],
  ['ink', 'Midnight', 0x222746, 0x0c122e, 0x6176ac],
  ['fern', 'Clover', 0x209958, 0x065040, 0x9ddd46],
  ['pink', 'Berry', 0xec4393, 0x9d145b, 0xff95ba],
  ['orange', 'Orange', 0xff7020, 0xbd3814, 0xffb747],
  ['wine', 'Burgundy', 0x9f174d, 0x540d31, 0xee6781]
].map(([id, name, base, dark, trim]) => ({
  id,
  name,
  base,
  dark,
  trim,
  ink: id === 'lemon' ? 0x172249 : 0xfffcf5
}))

// Coat, paws or shadow, chin, markings, iris and portrait ground.
export const roster = [
  [
    'rufus',
    'Rufus',
    'Red fox',
    'fox',
    'lagoon',
    1,
    0xff781f,
    0xbf3c0c,
    0xfff1d9,
    0x40202b,
    0xb65a16,
    0x42b8db
  ],
  [
    'lumi',
    'Lumi',
    'Snow hare',
    'hare',
    'blue',
    8,
    0xfff8ff,
    0xbdbbd2,
    0xfffcf7,
    0x74678a,
    0x4392cb,
    0x7e94e8
  ],
  ['bao', 'Bao', 'Panda', 'panda', 'scarlet', 12, 0xfff6e4, 0x242335, 0xfffaed, 0x23233c, 0xb96b25, 0x22b8a5],
  [
    'freja',
    'Freja',
    'Setter',
    'human',
    'violet',
    7,
    0xffb184,
    0xcb683f,
    0xffb184,
    0x92311d,
    0x4b9384,
    0xfaab45
  ],
  [
    'ziggy',
    'Ziggy',
    'Moon scout',
    'scout',
    'pink',
    42,
    0x93ef71,
    0x259a62,
    0xd2ffa6,
    0x186656,
    0x394094,
    0x667ce2
  ],
  [
    'taro',
    'Taro',
    'Bengal tiger',
    'tiger',
    'ink',
    23,
    0xff9f28,
    0xe9550e,
    0xfff7da,
    0x371e27,
    0xe8a431,
    0xf76051
  ],
  [
    'hilbert',
    'Hilbert',
    'Moose',
    'moose',
    'orange',
    64,
    0x9c522f,
    0x552638,
    0xf2b677,
    0x4a2722,
    0xc98729,
    0xfc9c38
  ],
  [
    'isak',
    'Isak',
    'Polar bear',
    'bear',
    'wine',
    5,
    0xfffbf0,
    0xc5bed5,
    0xfffcf3,
    0x826879,
    0x4b8bce,
    0x39b7c5
  ],
  [
    'malik',
    'Malik',
    'Spiker',
    'human',
    'lemon',
    10,
    0x9e5035,
    0x632736,
    0x9e5035,
    0x25182b,
    0xd38645,
    0x479ee8
  ],
  [
    'pixel',
    'Pixel',
    'Rally bot',
    'robot',
    'fern',
    99,
    0xdbeaf3,
    0x7386ab,
    0xfdfaff,
    0x1e2852,
    0x62fff9,
    0x9875ef
  ],
  [
    'pim',
    'Pim',
    'Red panda',
    'redpanda',
    'fern',
    18,
    0xb93c23,
    0x46212a,
    0xffe1be,
    0x4a1e27,
    0xffa134,
    0x45bfa2
  ],
  [
    'miso',
    'Miso',
    'Tuxedo cat',
    'cat',
    'lemon',
    13,
    0x303046,
    0x181727,
    0xfff7ed,
    0x17152d,
    0x5cc489,
    0xed82a1
  ],
  [
    'lotta',
    'Lotta',
    'Axolotl',
    'axolotl',
    'lagoon',
    16,
    0xffaaca,
    0xe24b86,
    0xffe2e5,
    0xe43570,
    0x9250d0,
    0x8a72e2
  ],
  [
    'nova',
    'Nova',
    'Astronaut',
    'space',
    'orange',
    11,
    0xffffff,
    0xb4c7e4,
    0xedf7ff,
    0x25335a,
    0x73fdfa,
    0x5b7adc
  ],
  ['bibi', 'Bibi', 'Bumblebee', 'bee', 'ink', 6, 0xffc523, 0xca6608, 0xffeb83, 0x39263a, 0xac4b29, 0x46a9d4],
  [
    'sprout',
    'Sprout',
    'Seedling',
    'bud',
    'fern',
    3,
    0x78e8aa,
    0x21a36c,
    0xd4f9af,
    0x178c53,
    0x206156,
    0xf09c44
  ],
  [
    'cosmo',
    'Cosmo',
    'Space jelly',
    'orb',
    'lemon',
    0,
    0xa27cf4,
    0x5a35af,
    0xceacfc,
    0x572987,
    0x49c6dc,
    0x3c74ca
  ],
  [
    'ripple',
    'Ripple',
    'Royal drop',
    'drop',
    'violet',
    77,
    0x3ecdf8,
    0x2670e1,
    0xa2faff,
    0x205dc5,
    0x1455a4,
    0xef758c
  ],
  [
    'ember',
    'Ember',
    'Dragon',
    'dragon',
    'blue',
    27,
    0xef4335,
    0x9e1930,
    0xffbe54,
    0x84263c,
    0x67c86d,
    0xe79b30
  ],
  [
    'karl',
    'Karl',
    'Mushroom',
    'cap',
    'scarlet',
    14,
    0xffe4b2,
    0xe09f69,
    0xffe4b2,
    0xbd1737,
    0x523060,
    0x2eb28d
  ]
].map(([id, name, kind, form, kit, number, fur, shade, chin, mark, iris, ground], index) => ({
  id,
  name,
  kind,
  form,
  kit,
  number,
  fur,
  shade,
  chin,
  mark,
  iris,
  ground,
  index,
  human: form === 'human',
  hard: form === 'robot' || form === 'space',
  fluffy: ['fox', 'hare', 'cat', 'moose', 'redpanda', 'panda', 'bear', 'tiger', 'bee'].includes(form)
}))

const members = new Map(roster.map((a) => [a.id, a]))
const colors = new Map(jerseys.map((j) => [j.id, j]))
export function preset(id) {
  const { kit, number, id: character } = members.get(id) || roster[0]
  return { character, kit, number }
}
export function validLook(p) {
  return (
    !!p &&
    members.has(p.character) &&
    colors.has(p.kit) &&
    Number.isInteger(p.number) &&
    p.number >= 0 &&
    p.number <= 99
  )
}
export function appearance(p) {
  return validLook(p) ? { character: p.character, kit: p.kit, number: p.number } : preset(p?.character)
}
export function skin(p) {
  const { character, kit, number } = appearance(p)
  return {
    ...members.get(character),
    shirt: colors.get(kit),
    number,
    key: character + '-' + kit + '-' + number
  }
}
export const asHex = (color) => '#' + color.toString(16).padStart(6, '0')
export function opponent(level, p) {
  const ids = ['karl', 'lumi', 'ziggy', 'taro', 'nova']
  const i = ids[level] === p?.character ? (level + 2) % ids.length : level
  return preset(ids[i])
}
export function teams(local, me, other) {
  const a = appearance(me),
    b = appearance(other)
  return local === 1 ? [b, a] : [a, b]
}
