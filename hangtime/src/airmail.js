// The little courier only exists in the travel scene.
import { T, TAU, mesh, pipe, bar, group, cyl, oval, box, flat } from './kit.js'
import { slab, seal, metal, torus, silver } from './detail.js'
const gold = 0xffac00,
  cream = 0xfffaf3,
  lacquer = 0xee2d22,
  black = 0x181934,
  orange = 0xff7e23
export function courier(root) {
  const plane = group(root)
  const body = group(plane)
  const metalCap = silver()
  const ring = (x, r, d, c) => (cyl(body, c, x, 0, 0, r, r, d, 40).rotation.z = Math.PI / 2)
  const lathe = (pts, c) => {
    const g = new T.LatheGeometry(
      pts.map(([x, r]) => new T.Vector2(r, x)),
      44
    )
    const m = mesh(body, g, c)
    m.rotation.z = -Math.PI * 0.5
  }
  lathe(
    [
      [-1.429, 0.014],
      [-1.407, 0.119],
      [-1.082, 0.154],
      [-0.413, 0.262],
      [0.071, 0.322],
      [0.665, 0.348],
      [1.037, 0.304],
      [1.127, 0.202]
    ],
    gold
  )
  ring(0.983, 0.343, 0.227, lacquer)
  ring(0.852, 0.351, 0.037, 0xfff7ea)
  ring(1.109, 0.304, 0.054, metal('steel'))
  ring(1.129, 0.245, 0.064, black)
  lathe(
    [
      [1.117, 0.153],
      [1.198, 0.133],
      [1.256, 0.076],
      [1.289, 0.011]
    ],
    metalCap
  )
  for (const s of [-1, 1]) {
    // A tapered wing with yellow tips, two white identification stripes
    // and a crimson navigation light on its outer edge.
    const wing = group(body, 0.191, -0.078, 0.058 * s)
    wing.rotation.x = -0.071 * s
    slab(wing, gold, -0.177, 0.007, 1.02 * s, 0.742, 0.118, 2.021, 0.058, 0.045)
    oval(wing, gold, -0.177, 0.007, 2.01 * s, 0.372, 0.059, 0.249, 24)
    oval(wing, lacquer, -0.177, 0.011, 2.227 * s, 0.082, 0.031, 0.055, 16)
    for (let i = 0; i < 2; i++)
      slab(wing, cream, -0.177, 0.008, s * (1.422 + 0.282 * i), 0.752, 0.129, 0.116, 0.059, 0.042)
    pipe(
      wing,
      0xdb711a,
      [
        [-0.406, 0.068, 0.41 * s],
        [-0.406, 0.068, 1.873 * s],
        [-0.356, 0.044, 2.088 * s]
      ],
      0.0064
    )
    bar(body, black, [0.321, -0.133, s * 0.149], [0.463, -0.556, s * 0.306], 0.031, 0.032, 8)
    bar(body, metalCap, [-0.141, -0.213, s * 0.173], [0.463, -0.556, s * 0.306], 0.021, 0.028, 8)
    torus(body, black, 0.463, -0.548, s * 0.339, 0.105, 0.05)
    oval(body, gold, 0.463, -0.548, s * 0.341, 0.071, 0.043 + 0.028, 0.058)
    oval(body, metalCap, 0.463, -0.548, s * 0.399, 0.03)
    oval(body, lacquer, -1.132, 0.039, s * 0.335, 0.275, 0.059, 0.47)
    pipe(
      body,
      cream,
      [
        [-1.327, 0.087, s * 0.161],
        [-0.869, 0.11, s * 0.166],
        [-0.316, 0.092, s * 0.263]
      ],
      0.015,
      15,
      6
    )
  }
  oval(body, lacquer, -1.231, 0.207, 0.009, 0.261, 0.474, 0.054).rotation.z = 0.279
  for (let j = 0; j < 2; j++)
    box(body, cream, -1.322 + j * 0.023, 0.44 - 0.094 * j, 0, 0.397 + 0.03 * j, 0.042, 0.117, 0.02)
  bar(body, black, [-1.047, -0.072, 0], [-1.173, -0.243, 0], 0.026)
  torus(body, black, -1.173, -0.243, 0.006, 0.053, 0.026)
  const cockpit = group(body, -0.138, 0.276, 0)
  oval(cockpit, 0x602725, 0, 0, 0, 0.47, 0.135, 0.253)
  const rim = torus(cockpit, metal('copper'), 0, 0.038, 0, 0.315, 0.031, true, 34)
  rim.scale.set(1.494, 0.866, 1)
  oval(cockpit, 0x97f4f1, 0.374, 0.113, 0, 0.072, 0.158, 0.211)
  const fox = group(cockpit, -0.084, 0.361, 0)
  fox.rotation.y = 0.714
  oval(fox, 0x0898a1, 0, -0.24, 0, 0.212, 0.213, 0.2)
  oval(fox, orange, 0, 0.042, 0, 0.339, 0.269, 0.288, 32)
  for (const s of [-1, 1]) {
    oval(fox, cream, s * 0.128, -0.014, 0.178, 0.22, 0.144, 0.152, 26)
    const e = group(fox, 0.21 * s, 0.207, 0)
    e.rotation.z = -s * 0.266
    cyl(e, orange, 0, 0.067, 0, 0.018, 0.147, 0.319, 12)
    cyl(e, black, 0, 0.201, 0, 0.009, 0.064, 0.127, 12)
    cyl(e, 0xffb592, 0, 0.081, 0.063, 0, 0.094, 0.193, 11).scale.z = 0.6
    const lens = group(fox, s * 0.121, 0.167, 0.251)
    lens.rotation.y = s * 0.176
    torus(lens, 0x623526, 0, 0, 0, 0.105, 0.033)
    torus(lens, metalCap, 0, 0, 0.035, 0.083, 0.023)
    oval(lens, 0x152b53, 0, 0, 0.027, 0.094, 0.084, 0.06)
    oval(lens, flat(0x82fefa), -0.017, 0.031, 0.086, 0.041, 0.0097, 0.0049).rotation.z = 0.571
    oval(fox, black, s * 0.103, 0.003, 0.307, 0.022, 0.033, 0.024)
    oval(fox, cream, s * 0.047, -0.058, 0.288, 0.1, 0.074, 0.096)
  }
  oval(fox, black, 0, -0.041, 0.38, 0.058, 0.041, 0.054)
  torus(fox, cream, 0, -0.139, 0, 0.178, 0.054, true)
  const scarf = group(cockpit, -0.324, 0.192, -0.109)
  pipe(
    scarf,
    cream,
    [
      [0, 0, 0],
      [-0.252, 0.107, -0.128],
      [-0.511, 0.1, -0.14],
      [-0.804, 0.256, -0.171]
    ],
    0.052,
    17,
    6
  )
  seal(body, true)
  const prop = group(plane, 1.167, 0, 0)
  for (let i = 0; i < 3; i++) {
    const arm = group(prop)
    arm.rotation.x = (i * TAU) / 3
    oval(arm, metal('steel'), 0, 0.336, 0, 0.029, 0.333, 0.074)
    oval(arm, cream, 0, 0.614, 0, 0.024, 0.069, 0.042)
  }
  seal(prop)
  const disc = mesh(
    prop,
    new T.CircleGeometry(0.683, 45),
    flat(0xe1f8ff, { transparent: true, opacity: 0.134, depthWrite: false, side: T.DoubleSide })
  )
  disc.rotation.y = Math.PI * 0.5
  const streak = mesh(
    prop,
    new T.TorusGeometry(0.657, 0.012, 8, 23, 2.24),
    flat(0xffffff, { transparent: true, opacity: 0.49, depthWrite: false })
  )
  streak.rotation.y = Math.PI * 0.5
  return {
    plane,
    animate(t) {
      prop.rotation.x = t * 43
      prop.rotation.z = 0.017 * Math.cos(t * 21)
    }
  }
}
