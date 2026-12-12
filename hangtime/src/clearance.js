// A coarse elevation grid for the inspection camera, built on first use.
// The static district meshes already share local coordinates. Transient
// particles, clouds, the ball and players deliberately do not affect it.
export function roofline(neighborhood, id) {
  const scale = 1.5,
    n = 189,
    middle = (n - 1) / 2
  const cell = (x) => Math.max(0, Math.min(n - 1, Math.round(x / scale) + middle))
  const floor = id === 4 ? -10.816 : 0
  const roof = new Float32Array(n * n).fill(floor)
  function rectangle(x0, z0, x1, z1, y) {
    const ax = cell(x0),
      bx = cell(x1),
      az = cell(z0),
      bz = cell(z1)
    for (let i = az; i <= bz; i++)
      for (let j = ax; j <= bx; j++) {
        const k = i * n + j
        if (roof[k] < y) roof[k] = y
      }
  }
  for (const mesh of neighborhood.children) {
    if (!mesh.isMesh || !mesh.geometry.attributes.tint) continue
    const p = mesh.geometry.attributes.position.array,
      idx = mesh.geometry.index.array
    for (let i = 0; i < idx.length; i += 3) {
      const a = idx[i] * 3,
        b = idx[i + 1] * 3,
        c = idx[i + 2] * 3
      const h = Math.max(p[a + 1], p[b + 1], p[c + 1])
      if (h < floor + 3) continue
      rectangle(
        Math.min(p[a], p[b], p[c]),
        Math.min(p[a + 2], p[b + 2], p[c + 2]),
        Math.max(p[a], p[b], p[c]),
        Math.max(p[a + 2], p[b + 2], p[c + 2]),
        h
      )
    }
  }
  // Audience exhibits are independently animated rigs.
  const exhibits = [
    null,
    [6, 16, -12, -2, 7.72],
    null,
    null,
    [5, 16, -14, -1, 8.24],
    [5, 15, -13, -2, 10.28]
  ][id]
  if (exhibits) {
    const [x, u, z, v, y] = exhibits
    rectangle(x, z, u, v, y)
    rectangle(-u, z, -x, v, y)
  }
  const ramp = roof.slice()
  // Bidirectional distance field. Start rising before the roof reaches
  // the camera and smooth the step between a parapet and the street.
  for (const d of [1, -1]) {
    const start = d === 1 ? 1 : n - 2
    for (let j = start; j > 0 && j < n - 1; j += d)
      for (let i = start; i > 0 && i < n - 1; i += d) {
        const k = i + n * j,
          m = k - n * d
        ramp[k] = Math.max(
          ramp[k],
          Math.max(ramp[m], ramp[k - d]) - scale * 0.975,
          Math.max(ramp[m - 1], ramp[m + 1]) - scale * 1.38
        )
      }
  }
  function sample(x, z) {
    const u = Math.max(1, Math.min(n - 2, x / scale + middle))
    const v = Math.max(1, Math.min(n - 2, z / scale + middle))
    const dx = u - Math.floor(u),
      dz = v - Math.floor(v)
    const k = Math.floor(u) + n * Math.floor(v)
    return (
      (ramp[k] * (1 - dx) + ramp[k + 1] * dx) * (1 - dz) +
      (ramp[k + n] * (1 - dx) + ramp[k + n + 1] * dx) * dz
    )
  }
  return sample
}
