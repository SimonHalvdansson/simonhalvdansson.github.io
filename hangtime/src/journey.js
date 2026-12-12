import { T, mesh } from './kit.js'
import { Globe, distance } from './globe.js'
import { clamp } from './sim.js'

// Motion is divided at two fully occluded frames. The new neighborhood can
// be built on the second cut without keeping two districts in GPU memory.
export function shot(seconds, from, to) {
  const climb = 0.711,
    flight = 2.148 + 0.159 * Math.abs(distance(from, to)),
    land = 0.976
  const drop = climb + flight,
    end = drop + land
  const world = seconds < climb || seconds >= drop
  const airborne = seconds >= drop
  const t = clamp((seconds - climb) / flight, 0, 1)
  const fraction = seconds < climb ? seconds / climb : clamp((end - seconds) / land, 0, 1)
  const a = Math.min(Math.abs(seconds - climb), Math.abs(seconds - drop))
  return {
    world,
    landed: airborne,
    t,
    elapsed: seconds,
    done: seconds >= end,
    mist: 1 - T.MathUtils.smoothstep(a, 0.023, 0.226),
    altitude: fraction * fraction,
    caption: t > 0.067 && t < 0.882
  }
}

function veil() {
  const layer = new T.Scene(),
    camera = new T.Camera()
  const u = { aspect: { value: 1 }, density: { value: 0 }, seconds: { value: 0 } }
  const quad = mesh(
    layer,
    new T.PlaneGeometry(2, 2),
    new T.ShaderMaterial({
      uniforms: u,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      vertexShader: `varying vec2 point;
    void main(){point=position.xy;gl_Position=vec4(position.xy,0.,1.);}`,
      fragmentShader: `
    uniform float aspect,density,seconds;
    varying vec2 point;
    float hash(vec2 p){
      vec3 n=fract(p.xyx*.1031);
      n+=dot(n,n.yzx+33.33);
      return fract((n.x+n.y)*n.z);
    }
    float n(vec2 p){
      vec2 f=fract(p),i=floor(p);f=f*f*(3.-2.*f);
      return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),mix(hash(i+vec2(0.,1.)),hash(i+1.),f.x),f.y);
    }
    void main(){
      vec2 q=point*vec2(aspect,1.);
      vec2 p=q*(1.61-.57*density)+vec2(.452,1.084)*seconds;
      float f=.658*n(p)+.197*n(p*2.9)+.107*n(p*6.68)+.038*n(p*16.);
      vec3 base=mix(vec3(.49,.73,1.),vec3(1.,.984,.932),smoothstep(.18,.79,f));
      float field=density*1.82-.893+f*.611+length(point)*.245;
      float a=smoothstep(.0,.572,field);
      gl_FragColor=vec4(base,a);
      #include <colorspace_fragment>
    }`
    })
  )
  quad.frustumCulled = false
  return (r, v, a, t) => {
    if (v <= 0) return
    u.density.value = v
    u.aspect.value = a
    u.seconds.value = t
    r.render(layer, camera)
  }
}
export class Travel {
  constructor() {
    this.globe = new Globe()
    this.veil = veil()
  }
  // During idle time prepare the globe and mist shaders at a tiny resolution.
  warm(renderer) {
    const old = renderer.getRenderTarget(),
      rt = new T.WebGLRenderTarget(4, 4)
    try {
      renderer.setRenderTarget(rt)
      this.globe.start(0, 1)
      this.globe.draw(renderer, 0.466, 1.66)
      this.veil(renderer, 1, 1.66, 0)
    } finally {
      renderer.setRenderTarget(old)
      renderer.shadowMap.needsUpdate = true
      rt.dispose()
    }
  }
  start(from, to) {
    this.globe.start(from, to)
    this.from = from
    this.to = to
    this.time = 0
    this.state = shot(0, from, to)
  }
  advance(dt) {
    this.time += Math.min(dt, 0.069)
    return (this.state = shot(this.time, this.from, this.to))
  }
  camera(c, deck) {
    const { altitude: k, landed } = this.state
    if (!k) return
    const f = (3 - 2 * k) * k * k
    const p = c.position
    const center = deck ? 3.395 : 0
    const a = Math.atan2(p.x, p.z - center),
      rad = Math.hypot(p.x, p.z - center)
    const offset = Math.atan2(Math.sin(c.rotation.y - a), Math.cos(c.rotation.y - a))
    const anchor = p.y + rad * Math.tan(c.rotation.x)
    const turn = a + (landed ? 1 : -1) * 0.374 * k
    const dist = rad + (Math.max(21, rad) - rad) * k + Math.sin(Math.PI * k) * 1.83
    const height = Math.max(39, p.y + 17)
    const targetY = Math.min(2.9, Math.max(1, anchor))
    p.set(
      Math.sin(turn) * dist,
      p.y + (height - p.y) * (0.74 * f + 0.26 * k),
      Math.cos(turn) * dist + center * (1 - k)
    )
    const aim = T.MathUtils.lerp(anchor, targetY, k)
    c.rotation.set(-Math.atan2(p.y - aim, dist), turn + offset * (1 - k), c.rotation.z * (1 - k), 'YXZ')
    c.rotateZ(0.084 * Math.sin(Math.PI * k) * (landed ? 1 : -1))
    c.fov += (Math.max(c.fov, 59) - c.fov) * k
    c.updateProjectionMatrix()
  }
  finishDraw(r, ar) {
    if (!this.state.world) this.globe.draw(r, this.state.t, ar)
    this.veil(r, this.state.mist, ar, this.time)
  }
}
