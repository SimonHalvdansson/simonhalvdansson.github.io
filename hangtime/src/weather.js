import { T, V, mesh, group } from './kit.js'
import { district } from './model.js'

// Haze, zenith, water, sun. The entire horizon is geometry. Even the banks
// beyond the far baseline participate in the mirror pass.
const weather = {
  stockholm: [0xb3e2f6, 0x0567fc, 0x076eb9, 0xfff9c4, -0.52, 0.36, 0],
  lund: [0xc7ecf5, 0x0879ed, 0x1c776e, 0xfff4b1, 0.32, 0.4, 0],
  tyreso: [0xffac73, 0x7950a1, 0x663959, 0xffecaa, 0.18, 0.144, 0],
  ntnu: [0x183c6c, 0x030835, 0x243873, 0xf5fdff, -0.54, 0.296, 1],
  bcg: [0xe27c63, 0x101b60, 0x314477, 0xffdec3, 0.45, 0.185, 1],
  harmonic: [0xc363ff, 0x0b0738, 0x302070, 0xfac2ff, -0.55, 0.17, 1],
  varmdo: [0xffdaa0, 0x3c8fe2, 0x55a37e, 0xfffcdd, -0.45, 0.275, 0]
}
const noise = `
  float hash21(vec2 p){
    vec3 u=fract(p.xyx*.1031);
    u+=dot(u,u.yzx+33.33);
    return fract((u.x+u.y)*u.z);
  }
  float noise(vec2 uv){
    vec2 i=floor(uv),f=fract(uv);
    f=f*f*(3.-2.*f);
    return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1)),f.x),f.y);
  }
`
function skyDome(root, c, u) {
  const sky = mesh(
    root,
    new T.SphereGeometry(260, 42, 24),
    new T.ShaderMaterial({
      side: T.BackSide,
      depthWrite: false,
      uniforms: u,
      vertexShader: `
    varying vec3 ray;
    void main(){
      ray=position;
      gl_Position=projectionMatrix*vec4(mat3(viewMatrix)*ray,1.);
    }`,
      fragmentShader: `
    varying vec3 ray;
    uniform float clock,night,polar,cosmic,pole,dusk;
    uniform vec3 air,top,sun,toward;
    ${noise}
    void main(){
      vec3 v=normalize(ray);
      v.xz*=pole;
      float h=max(v.y,0.);
      vec3 sky=mix(air,top,1.-exp(-h*(night>.5?12.9:dusk>.5?5.1:7.6)));
      float ds=length(v-toward);
      vec3 sunbeam=sun*exp(-ds*4.45);
      sky+=sunbeam*(night>.5?.145:.83);
      sky+=sunbeam*(.7+1.1*dusk)*exp(-ds*9.);
      if(cosmic<.5){
        float r=.026+.036*dusk;
        sky=mix(sky,sun*1.54,1.-smoothstep(r-.001,r+.001,ds));
      }
      if(night>.5 && h>0.){
        vec2 st=v.xz/(h+.83)*142.;
        vec2 id=floor(st);
        float rand=hash21(id);
        float d=distance(fract(st),vec2(.5));
        float star=(.64+.36*sin(5.4*rand+clock*1.8))*(1.-smoothstep(.01,.065+.043*cosmic,d));
        sky+=step(.907,rand)*star*smoothstep(.015,.19,h);
        if(polar+cosmic>.5){
          vec2 a=vec2(v.x*2.+v.z*1.6+clock*.012,h*2.);
          float band=h-.058-.046*sin(v.x*9.+v.z*5.+clock*.15)-noise(a*vec2(1.2,.32))*.105;
          float k=exp(-9.82*abs(band))*(.48+noise(a*vec2(58.,.57))*.39)*smoothstep(-.042,.041,band);
          sky+=k*mix(mix(vec3(.0,1.,.53),vec3(.26,.06,.88),smoothstep(.05,.286,band)),vec3(.52,.025,.74),cosmic);
          sky+=cosmic*pow(noise(a*4.)*noise(a*7.9),2.)*vec3(.46,.06,.88);
        }
      }
      gl_FragColor=vec4(sky,1.);
      #include <colorspace_fragment>
    }`
    })
  )
  sky.frustumCulled = false
  sky.layers.enable(5)
  sky.renderOrder = -100
}

const seaHeight = -0.592
function ocean(root, u) {
  const mirror = new T.PerspectiveCamera(),
    ref = new T.WebGLRenderTarget(640, 384, { depthBuffer: true })
  const tex = new T.Matrix4()
  mirror.layers.set(5)
  mirror.userData.reflection = true
  Object.assign(u, { mirrorMap: { value: ref.texture }, refProj: { value: tex }, hasRef: { value: 0 } })
  const sea = mesh(
    root,
    new T.PlaneGeometry(330, 330).rotateX(-Math.PI / 2),
    new T.ShaderMaterial({
      uniforms: u,
      vertexShader: `
      uniform mat4 refProj;
      varying vec3 P;
      varying vec4 screen;
      void main(){
        vec4 p=modelMatrix*vec4(position,1.);
        P=p.xyz;
        screen=refProj*p;
        gl_Position=projectionMatrix*viewMatrix*p;
      }`,
      fragmentShader: `
      uniform sampler2D mirrorMap;
      uniform float clock,hasRef,pole,night,dusk,cosmic;
      uniform vec3 water,toward,sun,top,air;
      varying vec3 P;
      varying vec4 screen;
      ${noise}
      void main(){
        vec3 v=normalize(P-cameraPosition);
        vec2 p=P.xz*pole;
        float t=clock;
        vec2 q=vec2(p.x*1.04+p.y*.55,p.y*4.45);
        float a=noise(q+vec2(t*.469,t*.708)),b=noise(q*1.82-vec2(.5,t*.57));
        float n=a*.64+b*.36;
        float h=-v.y;
        vec2 uv=screen.xy/screen.w*.5+.5;
        uv+=vec2(b-.5,n-.5)*vec2(.016,.064)*(.67+h*.44);
        vec3 refl=mix(mix(air,top,h),texture2D(mirrorMap,clamp(uv,.002,.998)).rgb,hasRef);
        float glare=pow(max(dot(normalize(vec3(v.x*pole,h,v.z*pole)),toward),0.),46.);
        vec3 tint=water*(.71+.52*n+.29*noise(p*.22));
        vec3 color=mix(tint,refl,.39+.37*pow(1.-h,2.)+.09*night);
        color+=sun*glare*(.095+1.74*smoothstep(.51,.78,n));
        color+=vec3(1.,1.,.94)*smoothstep(.742,.88,n)*(.45+.31*sin(1.45*p.x+t))*(1.-.56*night);
        vec2 g=fract(p/3.);
        color+=cosmic*.29*vec3(.33,.52,1.)*(1.-smoothstep(.0,.012,min(min(g.x,g.y),min(1.-g.x,1.-g.y))));
        vec2 box=abs(p-vec2(.19,-.14))-vec2(7.18,8.92);
        float border=length(max(box,0.))+min(max(box.x,box.y),0.);
        color*=.52+.48*smoothstep(.22,1.62,border);
        color=mix(color,air,smoothstep(85.,149.,length(P.xz)));
        gl_FragColor=vec4(color,1.);
        #include <colorspace_fragment>
      }`
    }),
    0,
    seaHeight,
    0
  )
  const v = V(),
    above = V(1, -1, 1)
  return {
    dispose() {
      ref.dispose()
    },
    update(renderer, scene, camera, quality) {
      if (!quality) {
        u.hasRef.value = 0
        return
      }
      camera.updateMatrixWorld()
      mirror.position.copy(camera.position)
      mirror.position.y = 2 * seaHeight - camera.position.y
      mirror.up.set(0, 1, 0).applyQuaternion(camera.quaternion).multiply(above)
      camera.getWorldDirection(v).multiply(above).add(mirror.position)
      mirror.lookAt(v)
      mirror.projectionMatrix.copy(camera.projectionMatrix)
      mirror.updateMatrixWorld()
      tex.multiplyMatrices(mirror.projectionMatrix, mirror.matrixWorldInverse)
      const target = renderer.getRenderTarget(),
        sh = renderer.shadowMap.autoUpdate
      renderer.shadowMap.autoUpdate = false
      renderer.setRenderTarget(ref)
      renderer.clear()
      u.reverse.value = 1
      renderer.render(scene, mirror)
      u.reverse.value = 0
      renderer.setRenderTarget(target)
      renderer.shadowMap.autoUpdate = sh
      u.hasRef.value = 1
    }
  }
}

// Static architecture has its own one-shot sunlight pass. It does not
// burden the high-frequency player shadow map. Lights stay fixed to the
// neighbourhood when a peer looks down the opposite baseline.
// A single overhead pass stores coverage above four heights in RGBA.
// Filtered mip levels soften contact at the base of a wall or under a tree.
// Neither the orbiting camera nor switching ends needs another bake.
function ambientField(base) {
  const camera = new T.OrthographicCamera(-64, 64, 64, -64, 0.25, 99)
  camera.position.set(0, 54, 0)
  camera.up.set(0, 0, -1)
  camera.lookAt(0, 0, 0)
  camera.layers.set(7)
  const target = new T.WebGLRenderTarget(1024, 1024, {
    generateMipmaps: true,
    minFilter: T.LinearMipmapLinearFilter,
    magFilter: T.LinearFilter
  })
  const floor = { value: base }
  return {
    texture: target.texture,
    floor,
    bake(renderer, scene) {
      const material = new T.ShaderMaterial({
        uniforms: { floorHeight: floor },
        side: T.DoubleSide,
        blending: T.NoBlending,
        vertexShader: `
          varying float altitude;
          uniform float floorHeight;
          void main(){
            vec4 p=modelMatrix*vec4(position,1.);
            altitude=p.y-floorHeight;
            gl_Position=projectionMatrix*viewMatrix*p;
          }`,
        fragmentShader: `
          varying float altitude;
          void main(){
            vec4 m=vec4(.238,1.42,3.68,8.31);
            gl_FragColor=smoothstep(m,m+vec4(.319,.654,1.34,1.973),vec4(altitude));
          }`
      })
      const alpha = renderer.getClearAlpha(),
        old = scene.overrideMaterial
      scene.overrideMaterial = material
      renderer.setClearAlpha(0)
      renderer.setRenderTarget(target)
      renderer.clear()
      renderer.render(scene, camera)
      renderer.setClearAlpha(alpha)
      scene.overrideMaterial = old
      material.dispose()
    },
    dispose() {
      target.dispose()
    }
  }
}

function districtMaterial(u) {
  return new T.ShaderMaterial({
    uniforms: u,
    side: T.DoubleSide,
    vertexShader: `
      attribute vec4 tint;
      varying vec3 N,P,W;
      varying vec4 paint;
      varying vec3 shadeUV;
      uniform mat4 depthProj;
      uniform float pole;
      void main(){
        // All shadow lookups use the same unrotated district coordinates.
        // This includes moving trains, ducks, cars and boats.
        W=(modelMatrix*vec4(position,1.)).xyz;
        vec3 orientation=vec3(pole,1.,pole);
        P=W*orientation;
        N=normalize(mat3(modelMatrix)*normal)*orientation;
        paint=tint;
        shadeUV=(depthProj*vec4(P+N*.054,1.)).xyz*.5+.5;
        gl_Position=projectionMatrix*viewMatrix*vec4(W,1.);
      }`,
    fragmentShader: `
      varying vec3 N,P,W;
      varying vec4 paint;
      varying vec3 shadeUV;
      uniform float reverse,night,dusk,clock,penumbra,pole;
      uniform vec3 air,daylight;
      uniform sampler2D depthMap;
      uniform sampler2D coverage;
      uniform float floorHeight;
      float contact(vec3 n){
        float y=P.y-floorHeight;
        if(y>8.4||max(abs(P.x),abs(P.z))>63.)return 0.;
        vec2 uv=vec2(.5)+(P.xz+n.xz*.238)*vec2(.0078125,-.0078125);
        vec4 a=textureLod(coverage,uv,1.48)*.563+textureLod(coverage,uv,3.887)*.437;
        float m=mix(a.r,a.g,smoothstep(.064,.405,y));
        m=mix(m,a.b,smoothstep(.482,1.613,y));
        m=mix(m,a.a,smoothstep(1.806,3.83,y));
        return m*(1.-smoothstep(4.209,8.356,y))*(.73+.27*abs(n.y));
      }
      ${noise}
      float leaf(vec2 p){
        float seed=hash21(floor(p));
        vec2 uv=fract(p)-.5;
        uv.y+=uv.x*(seed-.5)*1.9;
        float blade=1.-smoothstep(.25,.48,length(uv*vec2(.92,1.63)));
        return blade*(seed-.36)*(1.-smoothstep(.48,1.32,length(fwidth(p))));
      }
      float shade(){
        if(any(greaterThan(abs(shadeUV-vec3(.5)),vec3(.499))))return 1.;
        float k=0.;
        for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
          float z=texture2D(depthMap,shadeUV.xy+vec2(float(i),float(j))*penumbra).x;
          k+=step(shadeUV.z-.00053,z);
        }
        return k/9.;
      }
      void main(){
        if(reverse>.5 && W.y<-.595)discard;
        int f=int(floor(paint.a*255.+.5));
        vec3 view=normalize(cameraPosition-W)*vec3(pole,1.,pole);
        vec3 n=normalize(N);
        vec3 rgb=pow(paint.rgb,vec3(2.18));
        float shadow=shade();
        float l=dot(n,daylight);
        float ambient=.449+.196*n.y;
        vec3 lit=vec3(.92,.983,1.091)*ambient+max(l,0.)*vec3(.813,.709,.545)*shadow;
        lit*=vec3(1.)-contact(n)*vec3(.517,.47,.377);
        lit*=mix(vec3(1.),vec3(.94,.705,.76),dusk);
        lit*=mix(vec3(1.),vec3(.474,.583,.897),night);
        vec2 q=vec2(abs(n.x)>abs(n.z)?P.z:P.x,P.y);
        if(f==2){
          vec2 cell=q*vec2(2.87,7.8);
          cell.x+=mod(floor(cell.y),2.)*.5;
          vec2 edge=abs(fract(cell)-.5);
          float w=clamp(1.4-fwidth(cell.y),0.,1.);
          rgb*=.87+.22*hash21(floor(cell));
          rgb+=vec3(.047,.04,.037)*w*max(smoothstep(.419,.49,edge.y),smoothstep(.46,.49,edge.x));
        }else if(f==3 || f==9 || f==4){
          float b=noise(P.xz*.55)+noise(P.xz*1.8)*.45+noise(P.xz*8.)*.24;
          rgb*=.694+b*.263;
          if(f==3){
            rgb+=vec3(.037,.023,.0)*b;
            vec2 tufts=P.xz*vec2(7.2,14.6);
            rgb*=1.+(noise(tufts)-.5)*.18*(1.-smoothstep(.5,1.6,length(fwidth(tufts))));
          }
          if(f==4){
            vec2 cell=abs(fract(P.xz*.78)-.5);
            rgb*=1.-.145*smoothstep(.475,.497,max(cell.x,cell.y));
          }
        }else if(f==5){
          vec2 grain=(abs(n.y)>.65?P.xz:q)*vec2(7.6,.73);
          float knot=noise(grain*.47);
          rgb*=.86+.18*knot+.13*noise(grain+1.22*knot);
        }else if(f==6){
          float incidence=1.-abs(dot(view,n));
          float sky=smoothstep(-.35,.69,reflect(-view,n).y);
          rgb+=vec3(.14,.29,.39)*incidence*incidence+vec3(.028,.077,.118)*sky;
          float band=fract((q.x+q.y*.7)*.18);
          rgb+=vec3(.076,.101,.134)*smoothstep(.53,.74,band)*(1.-smoothstep(.83,1.,band));
        }else if(f==7){
          // Blend across all three axes to avoid stretched flecks on the
          // tops and sides of the canopy. Fade tiny details at a distance.
          vec3 axis=n*n;
          vec3 uv=P*vec3(6.4,8.3,6.4);
          float flecks=dot(axis,vec3(leaf(uv.zy),leaf(uv.xz),leaf(uv.xy)));
          float light=noise(P.xz*1.92+P.y*.74);
          lit+=vec3(.95,1.,.72)*(.119+.068*n.y);
          rgb*=.764+.39*light+flecks*.55;
          rgb+=max(0.,flecks-.21)*vec3(.15,.14,.055);
        }else if(f==8){
          // Lay overlapping slate courses along each roof's ridge.
          vec2 uv=P.xz;
          if(abs(n.y)<.999){
            vec2 slope=normalize(n.xz);
            uv=vec2(dot(P.xz,vec2(slope.y,-slope.x)),P.y*length(n.xz)-n.y*dot(P.xz,slope));
          }
          vec2 tile=uv*vec2(2.52,2.96);
          float detail=1.-smoothstep(.47,1.39,length(fwidth(tile)));
          tile.x+=mod(floor(tile.y),2.)*.5;
          vec2 edge=fract(tile);
          float joint=max(smoothstep(.905,1.,edge.x),smoothstep(.79,1.,edge.y));
          float lip=1.-smoothstep(.0,.13,edge.y);
          rgb*=1.+detail*(.17*(hash21(floor(tile))-.5)-.34*joint+.2*lip);
        }else if(f==10){
          rgb*=.91+.21*noise(P.xz*vec2(.81,2.4)+clock*.49);
        }
        vec3 c=f==1?rgb*1.25:rgb*lit;
        float dist=length(cameraPosition-W);
        // Fade the far suburbs, keeping local landmarks crisp from the air.
        float fog=smoothstep(24.,133.,length(P.xz))*.74+smoothstep(14.,112.,dist)*.195;
        if(f==11){
          c=rgb*mix(vec3(.61,.782,1.05),vec3(1.177,1.21,1.25),clamp(.52+n.y*.51-.124*n.x,0.,1.));
          c*=mix(vec3(1.),vec3(1.03,.49,.48),dusk);
          fog=.175;
        }
        c=mix(c,air,pow(clamp(fog,0.,1.),1.49));
        gl_FragColor=vec4(c,1.);
        #include <colorspace_fragment>
      }`
  })
}
export function environment(env, c) {
  const [air, top, water, sun, x, y, night] = weather[c.id],
    color = (k) => ({ value: new T.Color(k) })
  const sunDir = V(c.dusk ? -0.59 : -0.48, 0.823, 0.456).normalize()
  const ortho = new T.OrthographicCamera(-65, 65, 65, -65, 0.5, 231)
  ortho.position.copy(sunDir).multiplyScalar(115)
  ortho.lookAt(0, 0, 0)
  ortho.layers.set(7)
  ortho.updateMatrixWorld()
  const n = 2048
  const target = new T.WebGLRenderTarget(n, n, { depthTexture: new T.DepthTexture(n, n) })
  const proj = new T.Matrix4().multiplyMatrices(ortho.projectionMatrix, ortho.matrixWorldInverse)
  const u = {
    air: color(air),
    top: color(top),
    sun: color(sun),
    water: color(water),
    clock: { value: 0 },
    pole: { value: 1 },
    toward: { value: V(x, y, -1).normalize() },
    night: { value: night },
    polar: { value: +(c.id === 'ntnu') },
    cosmic: { value: +(c.id === 'harmonic') },
    dusk: { value: c.dusk ? 1 : 0 },
    daylight: { value: sunDir },
    depthMap: { value: target.depthTexture },
    depthProj: { value: proj },
    reverse: { value: 0 },
    penumbra: { value: 0.76 / n }
  }
  const field = ambientField(c.id === 'bcg' ? -10.816 : c.id === 'varmdo' || c.id === 'ntnu' ? -0.59 : 0)
  u.coverage = { value: field.texture }
  u.floorHeight = field.floor
  const mat = districtMaterial(u)
  const neighborhood = group(env)
  neighborhood.name = c.spot
  const world = district(neighborhood, mat, 4098 + c.music, !!c.water)
  skyDome(env, c, u)
  const mirror = c.water ? ocean(env, u) : null
  let prepared = false
  function prepare(renderer, scene) {
    const depth = new T.MeshBasicMaterial({ side: T.DoubleSide, colorWrite: false })
    const state = renderer.getRenderTarget(),
      sh = renderer.shadowMap.autoUpdate
    renderer.shadowMap.autoUpdate = false
    const prev = scene.overrideMaterial
    scene.overrideMaterial = depth
    renderer.setRenderTarget(target)
    renderer.clear()
    renderer.render(scene, ortho)
    field.bake(renderer, scene)
    renderer.setRenderTarget(state)
    scene.overrideMaterial = prev
    renderer.shadowMap.autoUpdate = sh
    depth.dispose()
    prepared = true
  }
  return {
    world,
    neighborhood,
    sky(cam, t) {
      u.clock.value = t
    },
    prepass(renderer, scene, cam, quality, local) {
      if (!prepared) {
        neighborhood.rotation.y = 0
        prepare(renderer, scene)
      }
      u.pole.value = local ? -1 : 1
      neighborhood.rotation.y = local ? Math.PI : 0
      mirror?.update(renderer, scene, cam, quality)
    },
    invalidate() {
      prepared = false
    },
    dispose() {
      target.dispose()
      field.dispose()
      mirror?.dispose()
    }
  }
}
