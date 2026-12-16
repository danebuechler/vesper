// Vesper's orb: one purple sphere whose surface moves with sound (Three.js, custom shader).
// Reads the page's state from <body> classes (listening, thinking, speaking, alert), the mic level
// from window.vesperLevel, Vesper's own voice from window.vesperVoice() and hands from window.vesperHands.
import * as THREE from "./three.module.min.js";

const canvas = document.getElementById("orb");
const band = document.getElementById("orbband");
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

let renderer;
try {
  renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true});
} catch (e) {
  canvas.remove();
  document.body.classList.add("no-webgl");
  throw e;
}
renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
camera.position.z = 6;

// Ashima/Stefan Gustavson 3D simplex noise (MIT).
const NOISE = `
vec3 mod289(vec3 x){return x-floor(x*(1.0/289.0))*289.0;}
vec4 mod289(vec4 x){return x-floor(x*(1.0/289.0))*289.0;}
vec4 permute(vec4 x){return mod289(((x*34.0)+1.0)*x);}
vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-0.85373472095314*r;}
float snoise(vec3 v){
  const vec2 C=vec2(1.0/6.0,1.0/3.0); const vec4 D=vec4(0.0,0.5,1.0,2.0);
  vec3 i=floor(v+dot(v,C.yyy)); vec3 x0=v-i+dot(i,C.xxx);
  vec3 g=step(x0.yzx,x0.xyz); vec3 l=1.0-g; vec3 i1=min(g.xyz,l.zxy); vec3 i2=max(g.xyz,l.zxy);
  vec3 x1=x0-i1+C.xxx; vec3 x2=x0-i2+C.yyy; vec3 x3=x0-D.yyy;
  i=mod289(i);
  vec4 p=permute(permute(permute(i.z+vec4(0.0,i1.z,i2.z,1.0))+i.y+vec4(0.0,i1.y,i2.y,1.0))+i.x+vec4(0.0,i1.x,i2.x,1.0));
  float n_=0.142857142857; vec3 ns=n_*D.wyz-D.xzx;
  vec4 j=p-49.0*floor(p*ns.z*ns.z); vec4 x_=floor(j*ns.z); vec4 y_=floor(j-7.0*x_);
  vec4 x=x_*ns.x+ns.yyyy; vec4 y=y_*ns.x+ns.yyyy; vec4 h=1.0-abs(x)-abs(y);
  vec4 b0=vec4(x.xy,y.xy); vec4 b1=vec4(x.zw,y.zw);
  vec4 s0=floor(b0)*2.0+1.0; vec4 s1=floor(b1)*2.0+1.0; vec4 sh=-step(h,vec4(0.0));
  vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy; vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;
  vec3 p0=vec3(a0.xy,h.x); vec3 p1=vec3(a0.zw,h.y); vec3 p2=vec3(a1.xy,h.z); vec3 p3=vec3(a1.zw,h.w);
  vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));
  p0*=norm.x; p1*=norm.y; p2*=norm.z; p3*=norm.w;
  vec4 m=max(0.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.0); m=m*m;
  return 42.0*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));
}`;

const uniforms = {
  uTime: {value: 0}, uAmp: {value: 0.08}, uFreq: {value: 1.4},
  uDeep: {value: new THREE.Color("#1a0840")}, uMid: {value: new THREE.Color("#a855f7")},
  uLight: {value: new THREE.Color("#d8c8ff")}, uGlow: {value: 0.8},
};

const orb = new THREE.Mesh(
  new THREE.IcosahedronGeometry(1, 96),
  new THREE.ShaderMaterial({
    uniforms,
    vertexShader: NOISE + `
      uniform float uTime, uAmp, uFreq;
      varying vec3 vN; varying vec3 vView; varying float vD; varying float vY;
      float field(vec3 p){ return snoise(p*uFreq + vec3(0.0, uTime*0.35, uTime*0.2)) + 0.2*snoise(p*uFreq*2.0 - uTime*0.5); }
      void main(){
        float d = field(normal);
        vec3 pos = position + normal * d * uAmp;
        // normal from neighbouring displaced points, so the light follows the waves
        vec3 t = normalize(cross(normal, abs(normal.y) < 0.99 ? vec3(0,1,0) : vec3(1,0,0)));
        vec3 b = normalize(cross(normal, t));
        float e = 0.02;
        vec3 pt = position + t*e; vec3 pb = position + b*e;
        pt += normalize(pt) * field(normalize(pt)) * uAmp;
        pb += normalize(pb) * field(normalize(pb)) * uAmp;
        vec3 n = normalize(cross(pt - pos, pb - pos));
        if (dot(n, normal) < 0.0) n = -n;
        vD = d; vY = normal.y;
        vN = normalize(normalMatrix * n);
        vec4 mv = modelViewMatrix * vec4(pos, 1.0);
        vView = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform vec3 uDeep, uMid, uLight; uniform float uGlow;
      varying vec3 vN; varying vec3 vView; varying float vD; varying float vY;
      void main(){
        float fres = pow(1.0 - max(dot(vN, vView), 0.0), 2.6);
        float key = max(dot(vN, normalize(vec3(-0.35, 0.75, 0.55))), 0.0);
        // deep violet underneath, brighter orchid on top, shifted a little by the waves
        vec3 c = mix(uDeep, uMid, smoothstep(-0.9, 0.75, vY + vD * 0.3));
        c = mix(c, uLight, smoothstep(0.55, 1.0, key) * 0.45);   // soft highlight
        c += uLight * fres * uGlow * 0.55;                       // lit rim
        gl_FragColor = vec4(c, 1.0);
      }`,
  }),
);
scene.add(orb);

// Glow behind the orb: a camera-facing radial gradient.
const glowTex = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 256;
  const g = c.getContext("2d"), grd = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  grd.addColorStop(0, "rgba(255,255,255,.9)"); grd.addColorStop(0.35, "rgba(255,255,255,.35)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd; g.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
})();
const glowMat = new THREE.SpriteMaterial({map: glowTex, color: "#9333ea", transparent: true, opacity: 0.4,
  depthWrite: false, blending: THREE.AdditiveBlending});
const glow = new THREE.Sprite(glowMat);
glow.scale.setScalar(4.2);
glow.position.z = -1.2;
scene.add(glow);

// ------------------------------------------------------------------ states
// Purple throughout; each state shifts the hue a little and changes how the surface moves.
const STATES = {
  idle:      {mid: "#a855f7", light: "#f1e6ff", amp: 0.035, freq: 0.9, speed: 0.5, glow: 0.7},
  listening: {mid: "#b46cff", light: "#f6eeff", amp: 0.05,  freq: 1.1, speed: 0.8, glow: 0.95},
  thinking:  {mid: "#c84bf0", light: "#ffe0fb", amp: 0.06,  freq: 1.3, speed: 2.2, glow: 1.0},
  speaking:  {mid: "#b46cff", light: "#f6eeff", amp: 0.045, freq: 1.3, speed: 1.1, glow: 1.0},
  alert:     {mid: "#d0709a", light: "#ffe2bd", amp: 0.05,  freq: 1.1, speed: 0.7, glow: 1.0},
};
const cur = {amp: 0.035, freq: 0.9, speed: 0.5, glow: 0.7};
const want = new THREE.Color();
function stateName() {
  const c = document.body.classList;
  return c.contains("alert") ? "alert" : c.contains("thinking") ? "thinking" : c.contains("speaking") ? "speaking"
    : c.contains("listening") ? "listening" : "idle";
}

// ------------------------------------------------------------------ layout
function resize() {
  const W = innerWidth, H = innerHeight, r = band.getBoundingClientRect();
  renderer.setSize(W, H, false);
  camera.aspect = W / H;
  camera.setViewOffset(W, H, W / 2 - (r.left + r.width / 2), H / 2 - (r.top + r.height / 2), W, H);
  // The orb's diameter is about 62% of the band's smaller side.
  const frac = Math.min(r.width, r.height) * 0.62 / H;
  camera.position.z = 1 / (Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * Math.max(frac, 0.05));
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
new ResizeObserver(resize).observe(band);
resize();

// ------------------------------------------------------------------ frame loop
const clock = new THREE.Clock();
let t = 0, sound = 0;
const look = new THREE.Vector2(), lookWant = new THREE.Vector2();
function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);
  const name = stateName(), s = STATES[name];
  const voice = name === "speaking" && window.vesperVoice ? window.vesperVoice() : 0;
  const mic = name === "speaking" ? 0 : Math.min(1, window.vesperLevel || 0);
  const raw = name === "speaking" ? voice : mic * (name === "listening" ? 1 : 0.35);
  sound += (raw - sound) * (1 - Math.exp(-dt * (raw > sound ? 28 : 7)));   // quick attack, gentle release

  const k = 1 - Math.exp(-dt * 3.5);
  for (const key of ["amp", "freq", "speed", "glow"]) cur[key] += (s[key] - cur[key]) * k;
  uniforms.uMid.value.lerp(want.set(s.mid), k);
  uniforms.uLight.value.lerp(want.set(s.light), k);
  glowMat.color.lerp(want.set(s.mid), k);

  t += dt * cur.speed * (1 + sound * 1.2) * (reduce ? 0.2 : 1);
  uniforms.uTime.value = t;
  uniforms.uAmp.value = reduce ? 0.02 : cur.amp + sound * 0.12;
  uniforms.uFreq.value = cur.freq;
  uniforms.uGlow.value = cur.glow + sound * 0.6;

  const breathe = name === "idle" && !reduce ? Math.sin(performance.now() / 1000 * 1.1) * 0.015 : 0;
  orb.scale.setScalar(1 + breathe + sound * 0.06);
  glowMat.opacity = 0.32 + cur.glow * 0.15 + sound * 0.35;
  glow.scale.setScalar(4.0 + sound * 0.8);

  // A slight turn toward a pointing finger.
  const hands = (window.vesperHands && window.vesperHands.hands) || [];
  const p = hands.find(h => h.pose === "point");
  if (p) lookWant.set((p.lm[8][0] - 0.5) * 0.8, (p.lm[8][1] - 0.5) * 0.6); else lookWant.set(0, 0);
  look.lerp(lookWant, 1 - Math.exp(-dt * 3));
  orb.rotation.set(look.y, look.x + t * 0.05, 0);

  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
