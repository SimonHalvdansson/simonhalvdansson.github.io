// Small parametric surfaces used by the playable cast. Axes here match the
// field, in millimetres of the display model, with the floor at Y=0.
import { T, TAU, V, mesh } from './kit.js'
import { clamp, rng } from './sim.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
const mix = T.MathUtils.lerp
// Both sizes use the same parametric pattern and pose. The small models
// omit individual strands and sample the surfaces less often.
let gameSize = false
export function onCourt(create) {
  const previous = gameSize
  gameSize = true
  try {
    return create()
  } finally {
    gameSize = previous
  }
}
// Collect only pieces sharing a finish and a bone. The fur, knit and gloss
// use their own normals and UVs even where their colors match.
export function sew(g) {
  const batches = new Map()
  g.updateWorldMatrix(true, true)
  const inv = g.matrixWorld.clone().invert()
  g.traverse((el) => {
    if (!el.isMesh || !el.material.isShaderMaterial || !el.geometry.index) return
    const k = el.material
    if (!batches.has(k)) batches.set(k, [])
    batches.get(k).push(el)
  })
  for (const [material, pieces] of batches) {
    if (pieces.length < 2) continue
    const geos = pieces.map((el) =>
      el.geometry.clone().applyMatrix4(new T.Matrix4().multiplyMatrices(inv, el.matrixWorld))
    )
    const m = mesh(g, mergeGeometries(geos), material)
    m.castShadow = true
    for (const el of pieces) {
      el.removeFromParent()
      el.geometry.dispose()
    }
    for (const geo of geos) geo.dispose()
  }
}

export const orange = 0xff781f,
  ivory = 0xfff1d9,
  flame = 0xd84a18,
  teal = 0x049fa9,
  frost = 0xfafaf9,
  ink = 0x20203d,
  cocoa = 0x351921,
  seagreen = 0x006a79
export const color = (c, k = 1) => new T.Color(c).multiplyScalar(k)
export const tint = (c, b, t) => color(c).lerp(color(b), t)
const materials = {}
export function textile(kind = 'fur') {
  if (materials[kind]) return materials[kind]
  // A softbox key, warm low bounce and a cool backlight keep the silhouette
  // readable against all seven skies. Surface grain follows the limb's UVs.
  const m = new T.ShaderMaterial({
    defines: { [kind.toUpperCase()]: 1 },
    side: T.DoubleSide,
    vertexColors: true,
    vertexShader: `
      varying vec3 col,N,E;
      varying vec2 tc;
      void main(){
        vec4 v=modelViewMatrix*vec4(position,1.);
        N=normalize(normalMatrix*normal); E=-v.xyz;
        tc=uv; col=color;
        gl_Position=projectionMatrix*v;
      }`,
    fragmentShader: `
      varying vec3 col,N,E;
      varying vec2 tc;
      float hash(vec2 p){
        vec3 n=fract(p.xyx*.1031);
        n+=dot(n,n.yzx+33.33);
        return fract((n.x+n.y)*n.z);
      }
      float grain(vec2 p){
        vec2 f=fract(p),i=floor(p);
        f=f*f*(3.-2.*f);
        return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),
          mix(hash(i+vec2(0.,1.)),hash(i+1.),f.x),f.y);
      }
      void main(){
        vec3 e=normalize(E),n=normalize(N);
        if(dot(n,e)<0.) n=-n;
        float v=clamp(dot(n,e),0.,1.);
        float rim=1.-v;
        vec3 key=normalize(vec3(-.56,.67,.51));
        vec3 gloss=normalize(e+key);
        float silk=pow(max(0.,dot(n,gloss)),28.);
        float hot=pow(max(0.,dot(n,gloss)),108.);
        float lit=max(0.,dot(n,key));
        float fill=max(0.,dot(n,normalize(vec3(.43,.35,-.76))));
        vec3 light=vec3(.588,.443,.417)+lit*vec3(.762,.842,.94);
        light+=vec3(.46,.6,.79)*fill+vec3(.13,.183,.20)*n.y;
        light+=vec3(.11,.00,.062)*max(0.,-n.y);
        vec3 c=col*light;
        float fade=1.-smoothstep(1.2,3.4,max(length(dFdx(tc)),length(dFdy(tc))));
        #if defined(FUR)
          vec2 p=tc*vec2(1.31,.174);
          p.x+=1.32*sin(p.y*.261+p.x*.093);
          float f=grain(p)+.43*grain(p*vec2(.36,.221));
          c*=1.+(f-.714)*.357*fade;
          c+=vec3(.042,.023,.016)*max(0.,f-.71)*fade;
          c+=vec3(.72,.51,.21)*pow(rim,2.6)*(max(0.,dot(n,key))+.225);
          c+=silk*(c*.139+.015);
        #elif defined(KNIT)
          vec2 uv=tc*vec2(1.44,1.13);
          uv.x+=.25*sin(uv.y*2.);
          float rib=.45*sin(uv.x*3.14)*sin(uv.y*3.14)+grain(uv)-.5;
          c*=1.+fade*rib*.28;
          c+=fade*vec3(.056)*max(0.,rib);
          c+=silk*(.022+c*.1)+vec3(.22,.25,.29)*rim*rim*.58;
        #elif defined(SILK)
          c+=vec3(.136,.116,.12)*silk+vec3(.31,.33,.41)*hot;
          c+=pow(rim,3.)*vec3(.27,.33,.36);
        #elif defined(PUPIL)
          vec3 reflected=reflect(-e,n);
          float strip=smoothstep(.07,.51,reflected.y)*(1.-smoothstep(.19,.76,reflected.x));
          c=col*(.93+lit*.42)+vec3(.071,.08,.109)*strip;
          c+=.61*hot+.048*pow(rim,5.);
        #else
          c+=.037*silk+.128*hot+.04*rim*rim;
        #endif
        gl_FragColor=vec4(c,1.);
        #include <colorspace_fragment>
      }`
  })
  m.userData.shared = true
  return (materials[kind] = m)
}

// A regular parametric surface. The sampler returns [position,color,texture UV].
// Wrapped edges share normals but retain separate texture coordinates.
export function surface(
  root,
  kind,
  cols,
  rows,
  sample,
  { wrap = false, flip = false, cast = true, sampled = false } = {}
) {
  if (gameSize && !sampled) {
    cols = Math.max(5, Math.ceil(cols * 0.42))
    rows = Math.max(3, Math.ceil(rows * 0.4))
  }
  const pos = [],
    rgb = [],
    uv = [],
    idx = []
  for (let j = 0; j <= rows; j++)
    for (let i = 0; i <= cols; i++) {
      const u = i / cols,
        v = j / rows
      const [p, c, tex] = sample(u, v, i, j)
      pos.push(...p)
      rgb.push(...color(c).toArray())
      uv.push(...(tex || [u * 220, v * 220]))
      if (i && j) {
        const d = j * (cols + 1) + i,
          a = d - cols - 2,
          b = a + 1,
          f = d - 1
        if (flip) idx.push(a, d, b, a, f, d)
        else idx.push(a, b, d, a, d, f)
      }
    }
  const g = new T.BufferGeometry()
  for (const [name, values, n] of [
    ['position', pos, 3],
    ['color', rgb, 3],
    ['uv', uv, 2]
  ])
    g.setAttribute(name, new T.Float32BufferAttribute(values, n))
  g.setIndex(idx)
  g.computeVertexNormals()
  if (wrap) {
    const nor = g.attributes.normal
    for (let j = 0; j <= rows; j++) {
      const s = j * (cols + 1)
      const n = V()
        .fromBufferAttribute(nor, s)
        .add(V().fromBufferAttribute(nor, s + cols))
        .normalize()
      nor.setXYZ(s, n.x, n.y, n.z)
      nor.setXYZ(s + cols, n.x, n.y, n.z)
    }
  }
  const o = mesh(root, g, textile(kind))
  o.castShadow = cast
  return o
}
export function bead(root, k, c, x, y, z, a, b = a, d = a, n = 24) {
  if (gameSize) n = Math.max(7, Math.round(n * 0.355))
  const geom = new T.SphereGeometry(1, n, Math.ceil(n * 0.67))
  const tint = []
  const pos = geom.attributes.position,
    uv = geom.attributes.uv
  for (let i = 0; i < pos.count; i++) {
    const q = typeof c === 'function' ? c(pos.getX(i), pos.getY(i), pos.getZ(i)) : c
    tint.push(...color(q).toArray())
    uv.setXY(i, uv.getX(i) * TAU * a, uv.getY(i) * Math.PI * b)
  }
  geom.setAttribute('color', new T.Float32BufferAttribute(tint, 3))
  const part = mesh(root, geom, textile(k), x, y, z)
  part.scale.set(a, b, d)
  part.castShadow = true
  return part
}
export function spline(data, t) {
  const last = data.length - 1,
    i = Math.min(last - 1, Math.floor(t * last)),
    s = t * last - i
  const a = data[Math.max(i - 1, 0)],
    b = data[i],
    c = data[i + 1],
    d = data[Math.min(i + 2, last)]
  const at = (k) =>
    b[k] +
    0.5 *
      s *
      (c[k] - a[k] + s * (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k] + s * (-a[k] + 3 * b[k] - 3 * c[k] + d[k])))
  return b.map((_, k) => at(k))
}
// Revolve an elliptical profile around Y. Each ring can have its own
// centre and folds. The cross-section seam runs down the back.
export function revolve(
  root,
  kind,
  c,
  profile,
  { n = 48, m = profile.length * 3, warp, tex = [430, 180] } = {}
) {
  if (gameSize) {
    n = Math.max(7, Math.ceil(n * 0.45))
    m = Math.max(4, Math.ceil(m * 0.48))
  }
  const rings = Array.from({ length: m + 1 }, (_, i) => spline(profile, i / m))
  return surface(
    root,
    kind,
    n,
    m,
    (u, v, i, j) => {
      const [y, rx, rz = rx, cx = 0, cz = 0, k = 1] = rings[j],
        a = (u - 0.5) * TAU
      const co = Math.cos(a),
        sn = Math.sin(a)
      const pt = [cx + sn * rx, y, cz + co * rz]
      if (warp) warp(pt, a, v)
      const col = typeof c === 'function' ? c(a, v, ...pt) : c
      return [pt, color(col, k), [u * tex[0], v * tex[1]]]
    },
    { wrap: true, sampled: true }
  )
}

// Sweep a varying radius through a Catmull-Rom spine. Each row is sampled
// in the moving frame of the spine so the elbow and tail curve continuously.
export function sweep(
  root,
  kind,
  c,
  points,
  { n = 28, m = points.length * 5, width = 1, deep = 1, tex = 190, warp } = {}
) {
  if (gameSize) {
    n = Math.max(6, Math.ceil(n * 0.45))
    m = Math.max(4, Math.ceil(m * 0.45))
  }
  const curve = new T.CatmullRomCurve3(points.map((p) => V(...p)))
  const tube = curve.computeFrenetFrames(m, false)
  const len = curve.getLength()
  const radii = points.map((p) => [p[3]])
  const centers = []
  for (let j = 0; j <= m; j++) {
    const t = j / m,
      u = curve.getUtoTmapping(t)
    centers.push([curve.getPoint(u), Math.max(0.1, spline(radii, u)[0])])
  }
  return surface(
    root,
    kind,
    n,
    m,
    (u, v, i, j) => {
      const [center, r] = centers[j],
        a = u * TAU
      const point = center
        .clone()
        .addScaledVector(tube.normals[j], Math.cos(a) * r * width)
        .addScaledVector(tube.binormals[j], Math.sin(a) * r * deep)
        .toArray()
      if (warp) warp(point, a, v)
      const col = typeof c === 'function' ? c(a, v, ...point) : c
      return [point, col, [u * tex, v * len]]
    },
    { wrap: true, sampled: true }
  )
}

// A coat over the underlying volume. Tapered tufts bend away from the root,
// with small groups following the same growth direction.
export function pile(source, count, seed, groom) {
  if (gameSize) return
  // The strand lengths are in model units. A stretched sphere's vertices
  // start out on a unit sphere, so bake its axes before area sampling.
  const { x, y, z } = source.scale
  if (x !== 1 || y !== 1 || z !== 1) {
    source.geometry.scale(x, y, z)
    source.scale.set(1, 1, 1)
  }
  const rand = rng(seed),
    g = source.geometry
  const { position: p, color: c, normal: n } = g.attributes
  const geom = new T.BufferGeometry(),
    pts = [],
    colors = [],
    normals = [],
    uv = [],
    idx = []
  let total = 0
  const tri = g.index.array,
    areas = []
  for (let i = 0; i < tri.length; i += 3) {
    const a = V().fromBufferAttribute(p, tri[i]),
      b = V().fromBufferAttribute(p, tri[i + 1]),
      d = V().fromBufferAttribute(p, tri[i + 2])
    total += b.sub(a).cross(d.sub(a)).length()
    areas.push(total)
  }
  const q = V(),
    tmp = V(),
    N = V(),
    col = V()
  function pick(out, attr, a, b, d, r, s) {
    return out
      .fromBufferAttribute(attr, a)
      .multiplyScalar(1 - r - s)
      .addScaledVector(tmp.fromBufferAttribute(attr, b), r)
      .addScaledVector(tmp.fromBufferAttribute(attr, d), s)
  }
  for (let i = 0; i < count; i++) {
    let lo = 0,
      hi = areas.length - 1
    const t = total * rand()
    while (lo < hi) {
      const j = (lo + hi) >> 1
      if (areas[j] >= t) hi = j
      else lo = j + 1
    }
    const a = tri[lo * 3],
      b = tri[lo * 3 + 1],
      d = tri[lo * 3 + 2]
    let r = rand(),
      s = rand()
    if (r + s > 1) {
      r = 1 - r
      s = 1 - s
    }
    pick(q, p, a, b, d, r, s)
    pick(N, n, a, b, d, r, s).normalize()
    pick(col, c, a, b, d, r, s)
    const guide = groom(q, N)
    if (!guide) continue
    const [dx, dy, dz, len, spread = 1.25] = guide
    const dir = V(dx, dy, dz).normalize()
    dir.addScaledVector(N, -dir.dot(N) + rand() * 0.35 + 0.38).normalize()
    const cross = V().crossVectors(N, dir).normalize()
    dir.addScaledVector(cross, (rand() - 0.5) * 0.45)
    const root = pts.length / 3
    const width = spread * (0.38 + 0.85 * rand()),
      variation = 0.73 + 0.46 * rand()
    const tip = q.clone().addScaledVector(dir, len * (0.49 + 0.59 * rand()))
    for (const k of [-1, 1, 0]) {
      const u = k
        ? q
            .clone()
            .addScaledVector(N, -0.48)
            .addScaledVector(cross, width * k)
        : tip
      pts.push(...u.toArray())
      normals.push(...N.toArray())
      colors.push(
        ...col
          .clone()
          .multiplyScalar(variation * (k ? 1 : 1.29))
          .toArray()
      )
      uv.push(k * width + 18, k ? 0 : len)
    }
    idx.push(root, root + 1, root + 2)
  }
  for (const [name, arr, size] of [
    ['normal', normals, 3],
    ['position', pts, 3],
    ['color', colors, 3],
    ['uv', uv, 2]
  ])
    geom.setAttribute(name, new T.Float32BufferAttribute(arr, size))
  geom.setIndex(idx)
  const coat = mesh(source, geom, textile('fur'))
  return coat
}
