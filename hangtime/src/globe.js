import { T, TAU, V, group, flat, mesh, oval } from './kit.js'
import { islets, R, STEP, latitudes } from './islets.js'
import { clamp, rng } from './sim.js'
import { seal, torus, gold, halo } from './detail.js'
import { courier } from './airmail.js'

const mix = T.MathUtils.lerp,
  smooth = T.MathUtils.smoothstep
const at = (a, b, x) => smooth(x, a, b)
const wave = (x) => Math.sin(Math.PI * clamp(x, 0, 1))
const noise = `
  float hash(vec2 p){
    vec3 n=fract(p.xyx*.1031);
    n+=dot(n,n.yzx+33.33);
    return fract((n.x+n.y)*n.z);
  }
  float noise2(vec2 p){
    vec2 f=fract(p),i=floor(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),
      mix(hash(i+vec2(0.,1.)),hash(i+1.),f.x),f.y);
  }
`
function cosmos(root, u) {
  const quad = mesh(
    root,
    new T.PlaneGeometry(2, 2),
    new T.ShaderMaterial({
      uniforms: u,
      depthTest: false,
      depthWrite: false,
      vertexShader: `
      varying vec2 coord;
      void main(){
        coord=position.xy;
        gl_Position=vec4(coord,0.,1.);
      }`,
      fragmentShader: `
      uniform float clock,aspect,radius,offset;
      varying vec2 coord;
      ${noise}
      vec3 stars(vec2 p,float k){
        vec2 q=p*k,cell=floor(q);
        float r=hash(cell);
        vec2 c=fract(q)-.216-.613*vec2(hash(cell+12.),hash(cell-63.));
        float s=length(c);
        float t=.46+.48*pow(r,20.);
        float rays=exp(-abs(c.x)*230.-abs(c.y)*23.)+exp(-abs(c.x)*23.-abs(c.y)*230.);
        float star=exp(-s*103.)*2.35+exp(-s*23.)*.112+rays*.72;
        return mix(vec3(.35,.67,1.),vec3(1.,.89,.72),hash(cell+61.))*
          step(.862,r)*t*star*(1.67+.57*sin(clock*3.+r*190.));
      }
      void main(){
        vec2 p=coord*vec2(aspect,1.);
        float f=noise2(p*2.42+clock*.031)+.43*noise2(p*5.+12.52)+.12*noise2(p*11.);
        vec3 c=mix(vec3(.001,.002,.021),vec3(.009,.021,.151),clamp(f*.67+.1,0.,1.));
        float halo=abs(length(p+vec2(0,offset))-radius);
        c+=vec3(.055,.229,.643)*(exp(-halo*7.)*.714+exp(-halo*31.)*.86);
        c+=vec3(.014,.006,.07)*max(0.,p.x*p.y);
        c+=stars(p+clock*.005,10.)+stars(p*.817+clock*.014,28.);
        gl_FragColor=vec4(c,1.);
        #include <colorspace_fragment>
      }`
    })
  )
  quad.frustumCulled = false
  quad.renderOrder = -331
}
function sea(parent, u) {
  const sphere = mesh(
    parent,
    new T.SphereGeometry(R, 144, 85),
    new T.ShaderMaterial({
      uniforms: u,
      vertexShader: `
      varying vec3 mat,eye,n;
      void main(){
        vec4 v=modelViewMatrix*vec4(position,1.);
        eye=-v.xyz;n=normalMatrix*normal;
        mat=position;
        gl_Position=projectionMatrix*v;
      }`,
      fragmentShader: `
      uniform float clock;
      varying vec3 mat,eye,n;
      ${noise}
      void main(){
        vec3 v=normalize(eye),q=normalize(n);
        float side=clamp(dot(q,v),0.,1.),rim=1.-side;
        vec2 p=vec2(7.36*atan(mat.x,mat.z),mat.y)+mat.z*vec2(.07,.013);
        vec2 st=p*vec2(5.9,17.2)+1.32*noise2(p*2.71+clock*.06)+.476*sin(p*.708);
        float a=noise2(st+vec2(clock*.42,-clock*1.19));
        float b=noise2(st*1.773-vec2(clock*1.1,-.41*clock));
        float c=noise2(p*.62+mat.z*.43+clock*.029);
        float band=.71*a+.38*b;
        vec3 sun=normalize(vec3(-.56,.72,.14));
        vec3 normal=normalize(q+vec3(a-.5,b-.5,0.)*.34);
        vec3 sea=mix(vec3(.001,.036,.178),vec3(.002,.27,.606),clamp(c*.77+band*.36+q.y*.4,0.,1.));
        sea*=.824+.47*max(0.,dot(sun,q))+.23*q.y;
        sea+=vec3(.015,.173,.228)*smoothstep(.683,.892,band);
        sea+=vec3(.92,.84,.64)*smoothstep(.84,.962,band)*.57;
        vec3 h=normalize(sun+v);
        float gloss=pow(max(0.,dot(normal,h)),69.);
        sea+=vec3(1.96,1.3,.72)*gloss;
        sea+=vec3(.18,.49,.94)*pow(rim,3.27);
        gl_FragColor=vec4(sea,1.);
        #include <colorspace_fragment>
      }`
    })
  )
  return sphere
}
function clouds(root) {
  const rand = rng(865)
  const formations = []
  for (let i = 0; i < 14; i++) {
    const a = (TAU * i) / 14 + 0.247,
      rad = 1.259 + rand() * 0.536
    const g = group(root),
      size = 0.47 + 0.69 * rand()
    for (let j = -2; j <= 2; j++) {
      const r = 0.21 + rand() * 0.186
      oval(
        g,
        0xfffafa,
        j * 0.324,
        (2 - Math.abs(j)) * 0.176 - 0.215,
        (rand() - 0.5) * 0.477,
        r * 1.15,
        r * 1.07,
        r,
        16
      )
      oval(g, 0xf3f6ff, j * 0.307, -0.241, 0.19 + rand() * 0.151, r * 1.152, r * 0.794, r, 13)
    }
    seal(g)
    formations.push({ g, x: Math.cos(a) * rad, y: Math.sin(a) * rad * 0.744, z: rand() * 6 - 4, size })
  }
  const rings = group(root)
  for (const s of [-1, 1]) {
    const loop = mesh(
      rings,
      new T.TorusGeometry(11.84 + s * 0.282, 0.024, 4, 183, 5.52),
      flat(s > 0 ? 0xffdbc0 : 0x73ddff, { transparent: true, opacity: 0.27, depthWrite: false })
    )
    loop.rotation.set(1.353, s * 0.239, 0.935 * s, 'YXZ')
  }
  rings.rotation.z = -0.105
  return (t, aspect, k) => {
    rings.rotation.y = t * 0.047
    rings.visible = k > 0.82
    for (const [i, { g, x, y, z, size }] of formations.entries()) {
      g.visible = k > 0.43
      if (!g.visible) continue
      g.position.set(
        R * x + (t - 2) * (i % 2 ? 1 : -1) * 0.33,
        (R * y + 0.31 * Math.cos(i + t)) * Math.max(1, 0.91 / aspect),
        z
      )
      g.scale.setScalar(size * 1.214 * at(0.43, 0.99, k))
    }
  }
}

function marker(scene) {
  const g = group(scene)
  const p = new T.Shape()
  p.moveTo(0, -0.058)
  p.bezierCurveTo(-0.106, 0.031, -0.425, 0.413, -0.425, 0.619)
  p.bezierCurveTo(-0.425, 1.183, 0.425, 1.183, 0.425, 0.619)
  p.bezierCurveTo(0.425, 0.413, 0.106, 0.031, 0, -0.058)
  const hole = new T.Path()
  hole.absarc(0, 0.616, 0.197, 0, TAU)
  p.holes.push(hole)
  const opts = { depth: 0.101, bevelThickness: 0.061, bevelSize: 0.03, bevelSegments: 4, curveSegments: 22 }
  mesh(g, new T.ExtrudeGeometry(p, opts), 0xffae00)
  torus(g, gold(), 0, 0.616, 0.148, 0.201, 0.024)
  halo(g, 0, 0.009, 0.056, 0xffce23, 1.725)
  halo(g, -0.237, 0.923, 0.153, 0xfffae9, 0.77)
  seal(g, true)
  return g
}
const radial = (target, a, b, d) =>
  target.set(Math.sin(a) * Math.cos(b) * d, Math.sin(b) * d, Math.cos(a) * Math.cos(b) * d)
export function distance(from, to) {
  return ((to - from + 10) % 7) - 3
}

export class Globe {
  constructor() {
    const scene = (this.scene = new T.Scene())
    const world = (this.world = group(scene))
    this.cam = new T.PerspectiveCamera(31, 1, 0.056, 148)
    const u = (this.uniforms = {
      clock: { value: 0 },
      aspect: { value: 1 },
      radius: { value: 1 },
      offset: { value: 0 }
    })
    cosmos(scene, u)
    sea(world, u)
    islets(world)
    this.cloud = clouds(scene)
    this.travel = courier(scene)
    this.pin = marker(scene)
    this.beacons = [0, 1].map(() =>
      torus(world, flat(0xffdb38, { transparent: true, depthWrite: false }), 0, 0, 0, 1, 0.037, false, 64)
    )
    const path = (this.route = new T.InstancedMesh(new T.SphereGeometry(1, 10, 8), flat(0xfff8df), 54))
    path.frustumCulled = false
    world.add(path)
    const light = (this.key = new T.DirectionalLight(0xffede0, 2.171))
    light.position.set(-8, 8, 10)
    light.castShadow = true
    Object.assign(light.shadow.camera, { left: -10, right: 10, top: 10, bottom: -10, near: 0.14, far: 34 })
    light.shadow.camera.updateProjectionMatrix()
    light.shadow.mapSize.set(1280, 1280)
    light.shadow.normalBias = 0.022
    light.shadow.bias = -0.000131
    const rim = new T.DirectionalLight(0x87dfff, 1.566)
    rim.position.set(4, 3, -6)
    const warm = new T.DirectionalLight(0xfff1c6, 1.343)
    warm.position.set(4, 1, 5)
    scene.add(light, rim, warm, new T.HemisphereLight(0xf3f7ff, 0x8faffc, 1.832))
  }
  start(from, to) {
    this.startL = from * STEP
    this.delta = STEP * distance(from, to)
    this.sign = Math.sign(this.delta)
    this.startLat = latitudes[from]
    this.endLat = latitudes[to]
    this.from = from
    this.to = to
    this.n = 22 + Math.round(9 * Math.abs(this.delta))
    this.path = []
    for (let i = 0; i < this.n; i++) this.path.push(this.trajectory(i / (this.n - 1)))
    const normal = radial(V(), this.startL + this.delta, this.endLat, 1)
    this.endpoint = normal.clone().multiplyScalar(R + 0.81)
    for (const o of this.beacons) {
      o.quaternion.setFromUnitVectors(V(0, 0, 1), normal)
      o.position.copy(normal).multiplyScalar(R + 0.29)
    }
  }
  trajectory(t) {
    const x = at(0, 1, t)
    const lat = mix(this.startLat, this.endLat, x)
    const rise = wave(t) ** 0.791
    const h = mix(lat, 0.414, rise)
    return radial(V(), this.startL + this.delta * x, h, R + 0.823 + 3.354 * rise)
  }
  draw(renderer, t, aspect, quality = true) {
    // t runs from the first close-up over the departure court to the
    // descending shot through the clouds over the new neighborhood.
    const { cam, scene, world, uniforms: u, travel, route, pin } = this
    const fly = at(0.118, 0.858, t),
      k = at(0, 0.298, t) * (1 - at(0.734, 1, t))
    const ease = at(0.016, 0.991, t)
    const far = 28.976 / Math.min(1, aspect * 0.952)
    cam.aspect = aspect
    cam.position.set(0, 0, mix(R + 3.66, far, k))
    cam.updateProjectionMatrix()
    const bob = Math.sin(fly * Math.PI * 2)
    const h = mix(this.startLat, this.endLat, ease)
    world.rotation.set(
      h * (1 - k) + 0.036 * k,
      -this.startL - this.delta * fly - this.sign * 0.228 * bob,
      -0.052 * wave(t) * this.sign,
      'ZXY'
    )
    world.position.y = -1.129 * k
    world.updateMatrixWorld()
    const half = cam.position.z * Math.tan((cam.fov * Math.PI) / 360)
    u.radius.value = (R / half) * 1.032
    u.offset.value = -world.position.y / half
    u.clock.value = t * 2.28
    u.aspect.value = aspect
    this.cloud(t * 2.68, aspect, k)
    // The plane flies in the rotating planet's local space. It banks with
    // the turn; the prop and trail stay independent of the planet's spin.
    const plane = travel.plane
    plane.position.copy(this.trajectory(fly)).applyMatrix4(world.matrixWorld)
    const s = at(0.13, 0.289, t) * (1 - at(0.704, 0.851, t))
    plane.visible = s > 0.004
    if (plane.visible) {
      plane.rotation.set(
        this.sign * (0.508 - 0.096 * bob),
        this.sign > 0 ? -0.584 : Math.PI + 0.584,
        0.154 * bob - 0.086,
        'YXZ'
      )
      plane.scale.setScalar(s * 0.883)
      plane.scale.z *= this.sign
      travel.animate(t * 2.19)
    }
    const p = this.endpoint.clone().applyMatrix4(world.matrixWorld)
    pin.position.copy(p)
    pin.position.y += 1.539 + 0.12 * Math.sin(t * 21)
    pin.rotation.y = -0.36 * this.sign + 0.394 * Math.cos(14 * t)
    const pop = at(0.312, 0.514, t) * (1 - at(0.784, 0.87, t)) * at(1.12, 4.136, p.z)
    const clearance = plane.visible
      ? at(0.44, 2.09, Math.abs(plane.position.x - p.x) + 0.35 * Math.abs(plane.position.y - p.y - 1.55))
      : 1
    pin.scale.setScalar(pop * (1.286 + 0.091 * Math.sin(24 * t)) * clearance)
    pin.visible = pop * clearance > 0.01
    for (const [i, o] of this.beacons.entries()) {
      o.visible = pop > 0.01
      const f = (i * 0.5 + t * 3.18) % 1
      o.scale.setScalar(2.461 + f * 0.61)
      o.material.opacity = 0.49 * (1 - f) * pop
    }
    const dummy = new T.Object3D()
    route.count = 0
    for (const [i, v] of this.path.entries()) {
      const alpha = i / (this.n - 1)
      const factor = at(-0.051, 0.026, fly - alpha) * at(-0.76, -0.59, alpha - fly) * s
      if (factor < 0.011) continue
      dummy.position.copy(v)
      dummy.scale.setScalar(factor * 0.0601)
      dummy.updateMatrix()
      route.setMatrixAt(route.count++, dummy.matrix)
    }
    route.instanceMatrix.needsUpdate = true
    renderer.shadowMap.autoUpdate = true
    renderer.clear()
    renderer.render(scene, cam)
  }
}
