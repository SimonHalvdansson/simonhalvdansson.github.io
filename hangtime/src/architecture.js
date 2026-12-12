import { both, HALF, BRICK, GLASS, SLATE, PAVE, GLOW, SNOW, tint } from './model.js'
export function ridge(b, w, d, h, rise, c = 0x514551, wall = 0x94462a, snow = false) {
  const k = w / 2 + 0.177,
    a = d / 2 + 0.19,
    top = h + rise
  for (const s of both) {
    b.tri(wall, [s * w * 0.5, h, -a], [s * w * 0.5, h, a], [s * w * 0.5, top, 0], BRICK)
    b.quad(c, [-s * k, h, s * a], [s * k, h, s * a], [s * k, top, 0], [-s * k, top, 0], snow ? SNOW : SLATE)
    b.block(tint(c, 0.68), 0, h - 0.076, a * s, w + 0.43, 0.153, 0.119)
    b.beam(c, [k * s, h, -a], [k * s, top, 0], 0.137)
    b.beam(c, [k * s, h, a], [k * s, top, 0], 0.137)
  }
  b.block(c, 0, top, 0, w + 0.49, 0.143, 0.195)
}
export function ventilate(b, x, y, z, n = 3) {
  b.block(0x5b606b, x, y + 0.062, z, n * 0.62 + 0.35, 0.17, 0.96)
  for (let k = 0; k < n; k++) {
    const v = b.at(x - (n - 1) * 0.31 + k * 0.62, y + 0.13, z)
    v.block(0xb7c4c8, 0, 0.23, 0, 0.536, 0.46, 0.69)
    v.tower(0x475664, 0, 0.47, 0, 0.21, 0.21, 0.032, 8)
    v.block(0x859ca5, 0, 0.508, 0, 0.33, 0.025, 0.032)
  }
}
export function panels(b, x, y, z, cols = 6, rows = 4, s = 1) {
  const p = b.at(x, y, z, 0, s),
    w = cols * 1.245,
    d = rows * 0.785
  p.block(0x394959, 0, 0.086, 0, w + 0.08, 0.163, d + 0.056)
  p.block(0x91b2bc, 0, 0.188, 0, w + 0.04, 0.043, d + 0.032)
  for (let j = 0; j < cols; j++)
    for (let k = 0; k < rows; k++) {
      const a = (j - (cols - 1) / 2) * 1.245,
        h = (k - (rows - 1) / 2) * 0.785
      p.plane(k % 2 ? 0x243d69 : 0x334f81, a, 0.22, h, 1.202, 0.745)
      p.plane(0x607ba4, a, 0.229, h, 0.016, 0.742)
    }
}
export function glassHall(b, x, y, z, w, h, d, glass = 0x3d6379, mullion = 0xaec6c8, night = false) {
  const p = b.at(x, y, z)
  p.block(glass, 0, h / 2, 0, w, h, d, GLASS)
  for (let j = 0; j < 4; j++) {
    const s = p.at(0, 0, 0, j * HALF),
      u = j % 2 ? d : w,
      r = (j % 2 ? w : d) * 0.5 + 0.012,
      n = Math.ceil(u / 0.99)
    for (let i = 0; i <= n; i++) {
      s.block(mullion, -u * 0.5 + (i * u) / n, h * 0.5, r, 0.064, h, 0.092)
      if (i < n && night)
        s.pane(0xffc67b, -u * 0.5 + ((i + 0.5) * u) / n, h * 0.39, r + 0.012, u / n - 0.087, h * 0.7, GLOW)
    }
    for (let i = 0; i < h; i += 1.62) s.block(mullion, 0, i, r, u + 0.043, 0.076, 0.089)
  }
  p.block(0xcad4d7, 0, h + 0.072, 0, w + 0.35, 0.175, d + 0.35)
}
// Expressed crosswalls, frame, recess, fanlight and sill. Distant blocks
// keep one opening per bay but omit the shallowest mouldings.
export function campusBlock(p, w, d, levels, config = {}) {
  const {
    c = 0xb85c44,
    step = 1.655,
    detail = 1,
    ribbon = false,
    cap = 0x48515c,
    finish = BRICK,
    pitch = 0,
    snow = false,
    entry = false
  } = config
  const h = levels * step + 0.477,
    cream = 0xe7d9c5
  p.block(0x827e80, 0, 0.177, 0, w + 0.117, 0.36, d + 0.117)
  p.block(c, 0, h / 2 + 0.128, 0, w, h - 0.255, d, finish)
  p.block(0x423940, 0, h - 0.118, 0, w + 0.231, 0.142, d + 0.25)
  p.block(cap, 0, h + 0.015, 0, w + 0.364, 0.147, d + 0.341, snow ? SNOW : SLATE)
  if (pitch) ridge(p, w, d, h + 0.06, pitch, cap, c, snow)
  for (let j = 0; j < 4; j++) {
    const s = p.at(0, 0, 0, j * HALF),
      u = j % 2 ? d : w,
      r = (j % 2 ? w : d) / 2
    const n = Math.max(1, Math.floor((u - 1) / (detail ? 1.41 : 1.79))),
      dx = (u - 0.96) / n
    const glass = [0x28506c, 0x24425a, 0x486582, 0x376887, 0x244259, 0x234363, 0x54758d]
    if (detail > 1) {
      const clad = 0x4c4642
      s.block(clad, 0, h - 0.081, r + 0.124, u + 0.286, 0.135, 0.175)
      s.block(tint(cap, 1.05), 0, h + 0.043, r + 0.194, u + 0.377, 0.07, 0.087)
      // Rainwater heads and boots project beyond the brick corners.
      for (const k of both) {
        const t = s.at(k * (u * 0.5 - 0.282), 0, r + 0.111)
        t.block(clad, 0, h - 0.266, 0.062, 0.191, 0.298, 0.181)
        t.block(0x755443, 0, h * 0.513, 0.013, 0.083, h - 0.61, 0.102)
        t.block(0x493533, 0, 0.384, 0.012, 0.123, 0.641, 0.144)
        t.beam(0x493533, [0, 0.149, 0.014], [0, 0.065, 0.372], 0.137)
        for (let m = 0; m < levels; m++) t.block(clad, 0, 0.461 + m * step, 0.011, 0.118, 0.068, 0.138)
      }
      if (!ribbon && !(j % 2)) {
        // Buttresses separate groups of window bays. The slight projection
        // picks up the sun at grazing angles on the two long elevations.
        for (let i = 3; i < n - 1; i += 4) {
          const x = (i - n / 2) * dx
          if (j === 0 && entry && Math.abs(x) < 2.44) continue
          s.block(tint(c, 0.958), x, h * 0.495, r + 0.064, 0.206, h - 0.411, 0.208, finish)
          s.block(tint(c, 0.826), x, 0.332, r + 0.074, 0.236, 0.499, 0.267, finish)
          s.block(0x8a7564, x, h - 0.252, r + 0.086, 0.269, 0.103, 0.261)
        }
        for (let i = 2; i <= n - 2; i += 3) {
          const x = (i - n / 2 + 0.5) * dx
          if (j === 0 && entry && Math.abs(x) < 2.77) continue
          s.block(0x726258, x, 0.398, r + 0.04, 0.72, 0.247, 0.046)
          for (let k = -1; k <= 1; k++) s.pane(0x282536, x, 0.397 + k * 0.067, r + 0.078, 0.61, 0.038)
        }
      }
    }
    if (j % 2 && config.blind) continue
    for (let l = 0; l < levels; l++) {
      const v = 0.269 + step * (0.5 + l),
        height = step * 0.591
      if (ribbon) {
        s.block(0x402e32, 0, v, r + 0.021, u - 0.736, height + 0.17, 0.058)
        if (detail) s.block(cream, 0, v - height / 2 - 0.03, r + 0.097, u - 0.79, 0.06, 0.18)
      }
      for (let i = 0; i < n; i++) {
        const x = (i + 0.5 - n / 2) * dx,
          ww = ribbon ? dx - 0.086 : Math.min(dx * 0.65, 1.026)
        const lit = p.r() < (snow ? 0.54 : 0.064)
        if (entry && j === 0 && l === 0 && Math.abs(x) < 1.675) continue
        if (detail && !ribbon) {
          s.pane(0x483138, x, v, r + 0.019, ww + 0.15, height + 0.16)
          s.pane(cream, x, v - 0.025, r + 0.038, ww + 0.072, height + 0.061)
          if (j === 0 || detail > 1)
            s.block(cream, x, v - height / 2 - 0.053, r + 0.082, ww + 0.17, 0.056, 0.18)
        }
        const z = r + (ribbon ? 0.065 : 0.057)
        s.pane(lit ? 0xffcf73 : p.pick(glass), x, v - 0.01, z, ww, height, lit ? GLOW : GLASS)
        if (detail > 1 || (detail && j === 0)) {
          s.pane(cream, x, v + 0.189, z + 0.019, ww, 0.048)
          s.pane(cream, x - 0.156, v, z + 0.021, 0.04, height)
          if (p.r() > 0.7) s.pane(0xbcc9cb, x, v + 0.347, z + 0.024, ww, 0.202)
        }
      }
    }
  }
  if (entry) {
    const u = p.at(0, 0, d / 2)
    u.block(0x243b4d, 0, 1.024, 0.025, 3.36, 2.05, 0.168)
    for (const s of both) {
      u.block(0x87ced6, s * 0.564, 0.898, 0.136, 1.047, 1.75, 0.104, GLASS)
      u.block(0xd68646, s * 0.103, 0.871, 0.213, 0.039, 0.414, 0.072)
      u.block(cream, s * 1.9, 1.14, 1.36, 0.096, 2.28, 0.096)
    }
    u.block(0x263038, 0, 2.233, 0.76, 4.557, 0.136, 1.706)
    u.block(0xfdf1bb, 0, 2.144, 1.563, 4.457, 0.045, 0.084, GLOW)
    u.block(0xb1a899, 0, 0.095, 1.075, 4.96, 0.189, 2.377, PAVE)
  }
  return h
}
// Set the outlying houses on city blocks. Reject plots occupied by bridges,
// the palace, the hill or the rail corridor, then vary the setbacks, heights,
// roof shapes and street trees. The street sides meet at a shared kerb.
export function suburbs(b, opts = {}) {
  const {
    snow = false,
    night = false,
    industrial = false,
    y = 0,
    dist = 74,
    campus = false,
    school = false,
    harbor = false,
    colors = [0xb96d4a, 0xe1b179, 0xc77858, 0xe7cba1, 0xb95939, 0xf2cf88]
  } = opts
  const step = 20.62
  for (let i = -5; i <= 5; i++)
    for (let j = -5; j <= 5; j++) {
      const x = i * step,
        z = j * step,
        r = Math.hypot(x, z)
      const X = Math.abs(i),
        Z = Math.abs(j)
      if (r > 129 || r < dist) continue
      if (snow && ((z < -14 && Z < 4 && X < 4) || (i === 0 && j === 3))) continue
      if (harbor && Z < 4 && j < 0 && X < 4) continue
      if (campus && ((X === 3 && Z <= 3) || (j === -3 && X <= 2) || (i === 4 && Z <= 1))) continue
      if (
        school &&
        ((X === 3 && Z <= 2) ||
          (i === -2 && Z <= 3) ||
          (j === -3 && i < 0 && i >= -2) ||
          (i === 0 && j === 3))
      )
        continue
      if (industrial && (j === -2 || j === -3 || (Z === 4 && j < 0 && X < 3) || (X === 3 && j === 1)))
        continue
      const raised = harbor && z < -55 && X <= 2
      const k = (i * 23 + 67 + j * 19) & 3
      const cell = b.at(x, raised ? 5.573 : y, z, k * HALF)
      const near = r < 88
      const w = 9 + b.r() * 5.56,
        D = 6.91 + b.r() * 3.016
      const shift = (b.r() - 0.5) * (14.166 - w)
      const height = industrial ? 8 + b.r() * 9 : snow ? 3 + b.r() * 6.35 : 4 + b.r() * 7.52
      const colour = b.pick(colors)
      const g = cell.at(shift, 0, -1.456)
      // Two lanes and a path run along each side of the lot. Only the middle
      // blocks carry furniture since the distant detail recedes into haze.
      cell.plane(snow ? 0x9fb0cd : industrial ? 0x392f42 : 0x71747b, 0, 0.013, 0, step, step)
      cell.plane(snow ? 0xdce5f7 : industrial ? 0x69606e : 0xb1afa5, 0, 0.042, 0, 16.921, 16.923, PAVE)
      cell.plane(
        snow ? 0xd7e2fa : industrial ? 0x474859 : campus ? 0x759347 : 0x92866f,
        0,
        0.071,
        -0.021,
        14.81,
        14.67,
        snow ? SNOW : PAVE
      )
      cell.plane(snow ? 0x91a6ca : 0xaa9d8a, shift, 0.086, 5.417, 2.931, 4.662)
      for (const d of both) {
        cell.plane(0xf5eace, 4.451 * d, 0.03, 10.277, 0.958, 0.062)
        cell.plane(0xf5eace, 10.277, 0.03, 4.451 * d, 0.062, 0.958)
      }
      g.block(colour, 0, height / 2, 0, w, height, D)
      const roof = snow ? 0xecf4ff : industrial ? 0x384656 : b.pick([0x883f27, 0x496466, 0x7c443d, 0x78423c])
      if (!industrial && k !== 1) ridge(g, w, D, height, 1.48, roof, colour, snow)
      else {
        g.block(roof, 0, height, 0, w + 0.39, 0.32, D + 0.45)
        g.block(tint(roof, 0.73), -0.137 * w, height + 0.491, -0.67, 4.409, 0.826, 2.805)
        g.block(roof, -0.137 * w, height + 0.929, -0.67, 4.579, 0.09, 3.013)
      }
      if (k === 1 || k === 3) g.block(roof, -w * 0.22, height + 1.11, -D * 0.1, 1.21, 2.43, 0.877)
      if (near) {
        g.block(tint(colour, 0.67), 0, 0.317, 0, w + 0.317, 0.747, D + 0.314)
        g.block(tint(colour, 1.263), 0, height - 0.196, 0, w + 0.219, 0.224, D + 0.224)
        g.block(0x263049, 0, 1.207, D / 2 + 0.213, 1.587, 2.351, 0.312)
        g.block(roof, 0, 2.39, D / 2 + 0.538, 2.844, 0.184, 1.274)
      }
      for (let side = 0; side < 4; side++) {
        const t = g.at(0, 0, 0, side * HALF),
          q = (side % 2 ? w : D) / 2,
          u = side % 2 ? D : w
        for (let l = 1.379; l < height - 0.52; l += 2.096) {
          if (industrial)
            t.pane(
              night && b.r() < 0.351 ? 0xeeaf63 : 0x354765,
              0,
              l,
              q + 0.073,
              u - 0.53,
              0.914,
              night ? GLOW : 0
            )
          else
            for (let v = -u / 2 + 1.296; v < u / 2 - 0.69; v += 2.115) {
              const lit = night && b.r() < 0.44
              if (side === 0 && l < 2 && Math.abs(v) < 1.38) continue
              t.pane(lit ? 0xffc467 : 0x384667, v, l, q + 0.058, 0.968, 1.143, lit ? GLOW : GLASS)
              if (near && side === 0) t.pane(0xead1b5, v, l - 0.587, q + 0.105, 1.126, 0.09)
            }
        }
      }
      if (near)
        for (const s of both) {
          const t = cell.at(5.062 * s, 0, 5.768, 0, 0.77 + b.r() * 0.369)
          t.tower(0x573a31, 0, 1.253, 0, 0.102, 0.177, 2.561, 5)
          if (snow) {
            t.tower(0x244e59, 0, 2.547, 0, 0.089, 1.552, 3.256, 6)
            t.tower(0xf3f8ff, 0, 3.041, 0, 0.012, 1.376, 2.934, 6)
          } else
            t.stone(
              school ? b.pick([0xff932f, 0xc84c1e]) : b.pick([0x51893c, 0x76a348, 0x3a642b]),
              0,
              3.415,
              0,
              1.959,
              2.399,
              1.892
            )
        }
    }
}
