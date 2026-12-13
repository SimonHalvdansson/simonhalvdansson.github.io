import { friend } from './crowd.js'
import { T, TAU, mesh, group, flat, matte, canvasTexture } from './kit.js'
import { both, GLOW, GLASS, HALF, gradTint } from './model.js'
import { halo } from './detail.js'
import { moving } from './traffic.js'
const ink = 0x22144c,
  cyan = 0x55eeff,
  plum = 0x5d37ad,
  pink = 0xff63dd,
  cream = 0xffeac4,
  orange = 0xff8a3f
// A travelling, windowed sinusoid on a cylindrical grid. This is actual
// displaced geometry. A second packet passes beneath the first in phase.
function soundHills(root, animate) {
  const geo = new T.PlaneGeometry(1, 1, 294, 39)
  const mat = new T.ShaderMaterial({
    side: T.DoubleSide,
    uniforms: { clock: { value: 0 }, kick: { value: 0 } },
    vertexShader: `
      uniform float clock,kick;
      varying vec2 grid;
      varying float lift;
      void main(){
        float a=uv.x*6.2831853;
        float w=uv.y,t=clock*.28;
        float radial=51.+w*39.;
        float k=.5+.5*cos(a*11.+w*7.-t);
        float q=.5+.5*sin(a*19.+t+w*6.);
        float envelope=exp(-10.5*(w-.51)*(w-.51));
        float y=1.+envelope*(7.9+(6.6+kick)*k+q*3.6+sin(a*6.-t)*3.);
        vec3 p=vec3(sin(a)*radial,y,cos(a)*radial);
        lift=y/24.;
        grid=vec2(uv.x*294.,uv.y*39.);
        gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
      }`,
    fragmentShader: `
      varying vec2 grid;varying float lift;
      void main(){
        vec2 v=abs(fract(grid-.5)-.5)/max(fwidth(grid),vec2(.0001));
        float line=1.-smoothstep(.0,1.13,min(v.x,v.y));
        vec3 c=mix(vec3(.095,.412,.977),vec3(.88,.055,.678),smoothstep(.12,.88,grid.y/39.));
        c=mix(c,vec3(.2,1.,1.),max(0.,.9-.092*grid.y));
        c*=.113+.21*lift+line*(.48+.42*lift);
        gl_FragColor=vec4(c,1.);
        #include <colorspace_fragment>
      }`
  })
  const m = mesh(root, geo, mat)
  m.frustumCulled = false
  m.layers.enable(5)
  animate.push((t, e, fft) => {
    mat.uniforms.clock.value = t
    mat.uniforms.kick.value = (fft?.[5] || 0) * 0.005 + e * 0.81
  })
}
function planet(root, animate) {
  const g = group(root, 39.744, 22.87, -63.181)
  const stripe = canvasTexture(64, 256, (p, w, h) => {
    const colors = [
      '#622098',
      '#b31c87',
      '#ee3c94',
      '#fe5c82',
      '#ffa781',
      '#ffb868',
      '#ffe3ac',
      '#ffb88e',
      '#fa8aae',
      '#7d2ab6'
    ]
    const grad = p.createLinearGradient(0, 0, 0, h)
    colors.forEach((c, i) => grad.addColorStop(i / (colors.length - 1), c))
    p.fillStyle = grad
    p.fillRect(0, 0, w, h)
    for (let j = 0; j < 50; j++) {
      p.fillStyle = j % 4 ? '#fff2db25' : '#631a6f36'
      p.fillRect(0, (j * 79) % h, w, j % 2 ? 2 : 1)
    }
  })
  const core = mesh(
    g,
    new T.SphereGeometry(6.17, 48, 36),
    matte(0xffffff, { map: stripe, emissive: 0x8c2459, emissiveIntensity: 0.191 })
  )
  g.rotation.set(0.232, 0.14, -0.214)
  for (let k = 0; k < 7; k++) {
    const start = 7.921 + k * 0.723
    const m = mesh(
      g,
      new T.RingGeometry(start, start + (0.18 + 0.207 * (k % 2)), 89),
      flat(k % 2 === 0 ? 0xffcc87 : 0xf983cb, {
        side: T.DoubleSide,
        transparent: true,
        opacity: 0.641,
        depthWrite: false
      })
    )
    m.rotation.x = -HALF
  }
  halo(g, 0, 0, -3.21, 0xff7cbf, 29.4, 0.621)
  animate.push((t) => {
    core.rotation.y = t * 0.119
    g.rotation.z = 0.224 + 0.026 * Math.cos(0.66 * t)
  })
}
function island(g, r, c) {
  const t = 0x3b216e
  g.turn(
    t,
    0,
    0,
    0,
    [
      [-2, r * 0.84],
      [-0.201, r * 0.932],
      [0.374, r],
      [0.482, r],
      [0.673, r * 0.939],
      [0.864, r * 0.921],
      [0.913, r * 0.915],
      [0.915, 0, 0, ink]
    ],
    40
  )
  for (const [y, rad] of [
    [-0.019, 0.985],
    [0.54, 1],
    [0.829, 0.939]
  ]) {
    g.tower(c, 0, y, 0, rad * r, rad * r, 0.079, 40, GLOW)
  }
}
function tower(g, h, r, c, n) {
  const glass = gradTint(0x201753, c, 0.201)
  g.at(0, 0.812, 0).turn(
    glass,
    0,
    0,
    0,
    [
      [0, r * 1.453],
      [h * 0.082, r * 1.045],
      [h * 0.897, r * 0.921],
      [h * 0.941, r * 0.921],
      [h, r * 0.619],
      [h, 0]
    ],
    n,
    GLASS
  )
  for (let i = 0; i < n; i++) {
    const a = (i * TAU) / n,
      gap = TAU / n
    const p = g.at(0, 0.839, 0, a)
    p.beam(c, [0, h * 0.087, r * 1.05], [0, h * 0.913, r * 0.942], 0.093, 0.086, GLOW)
    p.beam(ink, [0.097, h * 0.087, r * 1.053], [0.097, h * 0.913, r * 0.956], 0.079)
    const w = p.at(0, 0, 0, gap * 0.5),
      wide = r * 1.815 * Math.sin(gap * 0.5)
    for (let j = 0; j < Math.floor(h * 0.593); j++) {
      const k = (1 + j) * 1.168
      w.pane(
        j % 3 ? c : cream,
        0,
        k + 0.433,
        Math.cos(gap * 0.5) * r * (1.057 - (0.141 * k) / h),
        wide * 0.641,
        0.201,
        GLOW
      )
    }
  }
  for (const y of [0.13, 0.843, 0.914])
    g.tower(c, 0, 0.81 + h * y, 0, r * (1.113 - 0.137 * y), r * (1.113 - 0.137 * y), 0.106, n, GLOW)
  g.tower(0xab8bd3, 0, h + 1.033, 0, 0.211, r * 0.543, 0.483, n)
  g.tower(c, 0, h + 1.568, 0, 0.021, 0.081, 0.944, 6, GLOW)
  g.round(cream, 0, h + 1.986, 0, 0.114, 0.164, 0.114, 7, 4, GLOW)
}
function viaduct(b) {
  const n = 61,
    r = 28.449,
    arc = TAU / n
  for (let i = 0; i < n; i++) {
    const g = b.at(0, 0, 0, i * arc)
    const a = g.at(0, 0, r),
      c = gradTint(cyan, pink, (1 + Math.sin(i * 0.361)) * 0.5)
    a.tower(plum, 0, 1.115, 0, 0.301, 0.464, 3.671, 8)
    a.tower(c, 0, 2.298, 0, 0.395, 0.395, 0.147, 8, GLOW)
    const x = r * Math.sin(arc),
      z = r * Math.cos(arc) - r
    const at = (j) => [
      (x * j) / 10,
      1.65 + Math.sqrt(Math.max(0, 1 - (0.2 * j - 1) ** 2)) * 1.231,
      (z * j) / 10
    ]
    for (let k = 0; k < 10; k++) {
      a.beam(k % 2 ? 0xe3a5f6 : 0xac91e7, at(k), at(k + 1), 0.272, 0.869)
      const p = at(k),
        q = at(k + 1)
      p[2] -= 0.46
      q[2] -= 0.46
      a.beam(c, p, q, 0.066, 0.04, GLOW)
    }
    a.beam(0x602889, [0, 2.985, 0], [x, 2.985, z], 0.383, 1.804)
    a.beam(c, [0, 3.16, -0.911], [x, 3.16, z - 0.911], 0.098, 0.113, GLOW)
    for (let k = 0; k < 5; k++) {
      const p = a.at((x / 5) * (k + 0.5), 3.23, (z / 5) * (k + 0.5), arc / 2)
      p.block(0xffdada, 0, 0, 0, 0.553, 0.186, 1.737)
      if (k !== 2 && k !== 4) p.block(ink, 0.277, 0.151, 0.319, 0.306, 0.17, 1.097)
    }
  }
  // Two four-car trains follow the circumference of the keyboard.
}
function pods(b, root, animate) {
  for (let j = 0; j < 2; j++) {
    moving(
      b,
      root,
      animate,
      (p) => {
        for (let i = 0; i < 4; i++) {
          const v = p.at(0, 0, 0, i * 0.119).at(0, 3.742, 28.419)
          v.round(ink, 0, 0.1, 0, 1.766, 0.636, 0.669, 13, 7)
          v.round(j ? pink : cyan, 0, 0.347, 0, 1.513, 0.418, 0.587, 12, 5, GLOW)
          v.block(0x25144a, 0, 0.174, -0.622, 2.41, 0.276, 0.102)
          for (let k = -3; k <= 3; k++) v.pane(j ? cyan : orange, k * 0.299, 0.166, -0.68, 0.132, 0.137, GLOW)
        }
      },
      (g, t) => {
        g.rotation.y = t * 0.185 + j * Math.PI
      }
    )
  }
}
function deck(b, root, animate, x, z, s) {
  const y = 0.073,
    a = -s * 0.671,
    c = s > 0 ? pink : cyan,
    q = b.at(x, y, z, a)
  island(q, 3.166, c)
  const g = q.at(0, 0.917, 0)
  g.block(0x2c1956, 0, 0.211, 0, 4.956, 0.502, 3.092)
  g.block(0x543b78, 0, 0.481, 0, 5.021, 0.093, 3.151)
  g.block(ink, 0, 0.58, 0.009, 4.825, 0.119, 2.861)
  g.block(c, 0, 0.48, 1.582, 4.887, 0.06, 0.071, GLOW)
  const [X, Y, Z] = g.pt(-0.897, 0.717, 0)
  moving(
    b,
    root,
    animate,
    (t) => {
      t.tower(0xbcc2cb, 0, 0.004, 0, 1.312, 1.376, 0.172, 56)
      t.tower(0x120c1c, 0, 0.124, 0, 1.211, 1.211, 0.091, 56)
      for (let k = 0; k < 7; k++)
        t.tower(
          k % 2 ? 0x14101e : 0x392758,
          0,
          0.178 + 0.01 * k,
          0,
          1.124 - 0.094 * k,
          1.126 - 0.094 * k,
          0.014,
          56
        )
      t.tower(c, 0, 0.257, 0, 0.425, 0.422, 0.033, 21, GLOW)
      t.plane(ink, 0, 0.285, 0.201, 0.299, 0.082)
      t.tower(0xffffff, 0, 0.294, 0, 0.094, 0.094, 0.107, 8)
    },
    (d, t) => {
      d.position.set(X, Y, Z)
      d.rotation.y = a + t * 3.45
    }
  )
  for (let j = 0; j < 5; j++) {
    const p = g.at(0.73 + j * 0.333, 0.651, 0)
    const slider = Math.sin(j * 1.511) * 0.447 + 0.22
    p.block(0x9a9de5, 0, 0, 0.268, 0.038, 0.023, 1.725)
    for (let k = -4; k <= 4; k++)
      p.plane(0x9a9de5, -0.103, 0.002, 0.268 + k * 0.207, k ? 0.057 : 0.103, 0.024)
    p.block(0x4c3889, 0, 0.082, slider, 0.212, 0.184, 0.265)
    p.block(c, 0, 0.17, slider, 0.217, 0.034, 0.092, GLOW)
    p.tower(j % 2 ? orange : cyan, 0, 0.075, -1.006, 0.103, 0.126, 0.157, 16, GLOW)
    p.at(0, 0.157, -1.006, j * 1.7).plane(ink, 0, 0, 0.051, 0.028, 0.087)
  }
  g.beam(0xf0c7b3, [0.443, 0.977, -1.186], [-0.325, 0.991, -0.691], 0.098)
  g.block(0xf7d07e, -0.377, 0.991, -0.603, 0.172, 0.197, 0.31)
  g.sign(s > 0 ? 'FREQUENCY' : 'TIME', 0, 0.227, 1.598, 3.433, 0.371, '#fff9ec')
  const DJ = g.pt(0.042, 0.07, -1.943)
  moving(
    b,
    root,
    animate,
    (p) => {
      const d = p.at(0, 0, 0, 0, 1.633)
      friend(d, { kind: s > 0 ? 0 : 2, coat: c, wave: true })
      d.arch(ink, 0, 0.908, -0.038, 0.395, 0.069, 0.173, 15, 0, Math.PI)
      for (const i of both) {
        d.round(ink, i * 0.396, 0.896, 0, 0.093, 0.159, 0.119)
        d.round(c, i * 0.449, 0.902, 0, 0.049, 0.135, 0.105, 9, 5, GLOW)
      }
    },
    (o, t) => {
      o.position.set(DJ[0], DJ[1] + 0.089 * Math.abs(Math.sin(t * 3.475)), DJ[2])
      o.rotation.set(0.083, a + 0.144 * Math.sin(1.477 * t), 0.088 * Math.sin(t * 3.475), 'YXZ')
    }
  )
  for (const k of both) {
    const amp = g.at(2.421 * k, 0.161, -1.334, -k * 0.295)
    amp.block(ink, 0, 0.691, 0, 0.977, 1.692, 0.726)
    for (let j = 0; j < 2; j++) {
      const y = 0.32 + j * 0.768
      amp.arch(j ? c : orange, 0, y, 0.389, 0.303, 0.041, 0.057, 24, 0, TAU, GLOW)
      amp.round(0x3b2c6c, 0, y, 0.383, 0.271, 0.271, 0.133, 16, 7)
      amp.round(ink, 0, y, 0.497, 0.128, 0.128, 0.051, 12, 6)
    }
  }
}
export function synthCity(b, root, animate) {
  soundHills(root, animate)
  planet(root, animate)
  viaduct(b)
  pods(b, root, animate)
  harmonics(b, root, animate)
  for (let i = 0; i < 43; i++) {
    const x = (TAU * (i + 0.5)) / 43,
      r = 36.491 + b.r() * 8,
      c = gradTint(0x41efff, 0xff41bc, (1 + Math.cos(x * 4)) * 0.5)
    const p = b.at(Math.sin(x) * r, -0.36, Math.cos(x) * r, x)
    const size = 2.177 + b.r() * 1.577
    island(p, size, c)
    tower(p, 3.81 + b.r() * 6.611, size * 0.44, c, 6 + (i % 3))
  }
  for (const s of both) {
    deck(b, root, animate, 11.99 * s, 5.93, s)
    const hall = b.at(0, 0, 33.2 * s, s > 0 ? Math.PI : 0)
    island(hall, 6.71, orange)
    for (const k of both) {
      tower(hall.at(3.751 * k, 0, 0), 5.34, 1.414, k === 1 ? pink : cyan, 7)
      tower(hall.at(2.011 * k, 0, 1.877), 8.901, 1.028, k === 1 ? cyan : pink, 8)
    }
    tower(hall, 10.221, 1.658, cream, 10)
    for (let i = 0; i < 3; i++)
      hall.arch(
        i === 0 ? cream : i === 1 ? pink : cyan,
        0,
        0.949,
        -0.349 - i * 0.23,
        11.721 + 0.323 * i,
        0.113,
        0.096,
        61,
        0,
        Math.PI,
        GLOW
      )
    for (let k = 0; k < 4; k++) {
      const p = b.at(s * (18.217 + k * 1.678), -0.519, (k - 1.86) * 7.338, k * 0.4)
      island(p, 3.401, k % 2 ? cyan : pink)
      tower(p, 2.375 + 1.377 * k, 1.693, k % 2 ? pink : cyan, 8)
    }
  }
}

// Lissajous figures trace the ratio between the two rotating oscillators.
// Their phase markers ride round the curves above the outer sound towers.
function harmonics(b, root, animate) {
  for (const s of both) {
    const hub = b.at(36.564 * s, 12.526, 2.745, -s * 1.272)
    const c = s > 0 ? pink : cyan
    const trace = (u) => [
      Math.sin(3 * u + s * 0.47) * 7.116,
      4.225 * Math.sin(2 * u),
      1.716 * Math.cos(3 * u + s * 0.47) + 1.42
    ]
    for (let j = 0; j < 152; j++) {
      const col = gradTint(c, cream, (Math.sin((j * TAU) / 152) + 1) * 0.5)
      hub.beam(col, trace((j * TAU) / 152), trace(((j + 1) * TAU) / 152), 0.152, 0.103, GLOW)
    }
    moving(
      b,
      root,
      animate,
      (p) => {
        p.round(cream, 0, 0, 0, 0.416, 0.416, 0.416, 12, 7, GLOW)
      },
      (o, t) => o.position.set(...hub.pt(...trace(t * 0.398)))
    )
  }
}
