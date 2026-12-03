// Brain surface shader: procedural cortex look, 5-ALA view, scan paint, margin line.
// Colours are authored in display space; the output is written as is.

export const brainVertex = /* glsl */`
attribute float sulc;
attribute float tumour;
attribute float visible;
attribute float necrosis;
attribute vec4 paint;
varying vec3 vPos;
varying vec3 vN;
varying vec3 vView;
varying float vSulc;
varying float vT;
varying float vVis;
varying float vNec;
varying vec4 vPaint;
void main() {
  vPos = position;
  vSulc = sulc; vT = tumour; vVis = visible; vNec = necrosis; vPaint = paint;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vView = mv.xyz;
  vN = normalMatrix * normal;
  gl_Position = projectionMatrix * mv;
}`;

export const brainFragment = /* glsl */`
precision highp float;
uniform float uFl;        // 0 white light, 1 fluorescence
uniform float uTruth;     // ground truth overlay
uniform float uTime;
uniform float uDone;      // margin finished: the line glows
uniform vec3 uHit;        // beam spot, local mm
uniform float uHitOn;
uniform vec3 uHitCol;
uniform float uFoot;      // paint footprint radius, mm
uniform float uMM;        // world units per millimetre
varying vec3 vPos;
varying vec3 vN;
varying vec3 vView;
varying float vSulc;
varying float vT;
varying float vVis;
varying float vNec;
varying vec4 vPaint;

float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float fbm(vec3 p) { float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + vec3(7.1, 3.3, 5.7); a *= 0.5; } return s; }
// thin wandering lines: the zero set of a warped noise field
float vessel(vec3 p, float f, float w) {
  vec3 q = p * f;
  q += 1.6 * vec3(noise(q * 0.6 + 3.1), noise(q * 0.6 + 11.7), noise(q * 0.6 + 19.3));
  return 1.0 - smoothstep(0.0, w, abs(noise(q) - 0.5) * 2.0);
}

void main() {
  vec3 N = normalize(vN);
  vec3 V = normalize(-vView);

  // fine surface relief
  // height in millimetres, turned into view units so the slope is right at any scale
  float h = (fbm(vPos * 0.36) * 1.0 + noise(vPos * 1.1) * 0.10) * uMM;
  vec3 dpx = dFdx(vView), dpy = dFdy(vView);
  float hx = dFdx(h), hy = dFdy(h);
  vec3 r1 = cross(dpy, N), r2 = cross(N, dpx);
  float det = dot(dpx, r1);
  N = normalize(abs(det) * N - sign(det) * (hx * r1 + hy * r2));

  float deep = smoothstep(0.34, 0.86, vSulc);
  float mott = fbm(vPos * 0.11 + 4.0);

  // cortex
  vec3 gyr = vec3(0.90, 0.66, 0.62);
  vec3 sul = vec3(0.50, 0.19, 0.20);
  vec3 col = mix(gyr, sul, deep * 0.9);
  col *= 0.9 + 0.2 * mott;
  col = mix(col, vec3(0.96, 0.78, 0.70), 0.25 * smoothstep(0.5, 0.8, mott) * (1.0 - deep));

  // vessels: veins follow the sulci, a fine arterial net lies on the gyri
  float veinW = 0.030 + 0.050 * deep + 0.03 * vVis;
  float vein = vessel(vPos, 0.050, veinW) * smoothstep(0.12, 0.5, vSulc + 0.25 * mott);
  float fine = vessel(vPos + 31.0, 0.17, 0.045 + 0.05 * vVis) * 0.7;
  float cap = vessel(vPos + 77.0, 0.42, 0.06) * 0.28;
  col = mix(col, vec3(0.40, 0.05, 0.12), clamp(vein, 0.0, 1.0) * 0.9);
  col = mix(col, vec3(0.72, 0.10, 0.12), clamp(fine, 0.0, 1.0) * (0.55 + 0.45 * vVis));
  col = mix(col, vec3(0.70, 0.22, 0.22), cap);

  // the part of the lesion a surgeon can see: pale, swollen, more vessels
  float patchy = 0.75 + 0.5 * fbm(vPos * 0.25 + 9.0);
  float vis = clamp(vVis * patchy, 0.0, 1.0);
  col = mix(col, vec3(0.70, 0.60, 0.74) * (0.86 + 0.28 * mott), vis * 0.78);
  col = mix(col, vec3(0.50, 0.30, 0.48), vis * 0.35 * smoothstep(0.45, 0.75, fbm(vPos * 0.5 + 40.0)));
  col = mix(col, vec3(0.78, 0.70, 0.46), vNec * 0.75);

  // light: a lamp near the viewer, a cool rim, sky and floor fill
  vec3 L1 = normalize(vec3(0.35, 0.55, 0.78));
  vec3 L2 = normalize(vec3(-0.75, 0.25, 0.25));
  float d1 = clamp((dot(N, L1) + 0.30) / 1.30, 0.0, 1.0);
  float d2 = clamp(dot(N, L2), 0.0, 1.0);
  float ao = 1.0 - 0.60 * smoothstep(0.30, 1.0, vSulc);
  vec3 amb = mix(vec3(0.24, 0.17, 0.20), vec3(0.52, 0.53, 0.60), N.y * 0.5 + 0.5);
  vec3 lit = col * (amb * (0.55 + 0.45 * ao) + vec3(1.0, 0.96, 0.92) * d1 * 0.86 * ao + vec3(0.55, 0.65, 1.0) * d2 * 0.22);
  lit += vec3(0.30, 0.04, 0.03) * (1.0 - d1) * 0.22 * ao;          // blood-warm shadow side
  vec3 H = normalize(L1 + V);
  float wet = 1.0 - 0.7 * vNec;
  float sp = pow(max(dot(N, H), 0.0), 70.0) * 0.55 + pow(max(dot(N, H), 0.0), 14.0) * 0.10;
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  lit += vec3(1.0, 0.97, 0.95) * sp * wet * (0.5 + 0.5 * ao) + vec3(0.95, 0.72, 0.75) * fres * 0.22;

  // 5-ALA: violet-blue excitation, pink where the visible tumour takes up the dye
  float glowN = fbm(vPos * 0.33 + 21.0);
  float glow = smoothstep(0.30, 0.95, vVis * (0.55 + 0.9 * glowN)) * (1.0 - 0.85 * vNec);
  float faint = smoothstep(0.55, 1.0, vT) * (1.0 - glow) * 0.10 * glowN;
  vec3 blue = vec3(0.10, 0.10, 0.50) * (0.30 + 0.9 * d1 * ao) + vec3(0.25, 0.3, 0.9) * sp * 0.5 + vec3(0.12, 0.10, 0.5) * fres * 0.5;
  blue *= 1.0 - 0.55 * clamp(vein + fine * 0.6, 0.0, 1.0);
  vec3 flc = blue + vec3(1.0, 0.24, 0.42) * (glow * (0.75 + 0.35 * d1) + faint);
  lit = mix(lit, flc, uFl);

  // scan paint, laid on by the page as the beam sweeps
  float pa = vPaint.a;
  float shade = 0.50 + 0.55 * d1 * ao;
  float dots = 0.82 + 0.18 * step(0.5, fract(vPos.x * 0.9)) * step(0.5, fract(vPos.y * 0.9 + vPos.z * 0.4));
  lit = mix(lit, vPaint.rgb * shade * dots + vec3(1.0) * sp * 0.35, pa * 0.74);

  // ground truth, on request
  float hatch = step(0.5, fract((vPos.x + vPos.y * 0.6 - vPos.z * 0.3) * 0.42));
  lit = mix(lit, mix(vec3(1.0, 0.24, 0.66), vec3(1.0, 0.86, 0.94), hatch) * shade, uTruth * step(0.5, vT) * (0.30 + 0.30 * hatch));

  // margin: the line where tumour meets healthy, shown where it was scanned
  float fw = max(fwidth(vT), 1e-4);
  float edge = 1.0 - smoothstep(0.9, 2.2, abs(vT - 0.5) / fw);
  float seen = max(smoothstep(0.22, 0.5, pa), uTruth);
  float pulse = 0.75 + 0.25 * sin(uTime * 3.0) * uDone;
  lit = mix(lit, vec3(1.0), edge * seen * pulse);
  lit += vec3(0.18, 0.85, 0.75) * (1.0 - smoothstep(0.0, 9.0, abs(vT - 0.5) / fw)) * seen * uDone * 0.35;

  // beam spot and scan footprint
  float dh = distance(vPos, uHit);
  float spot = 1.0 - smoothstep(0.0, 1.5, dh);
  float ring = 1.0 - smoothstep(0.10, 0.45, abs(dh - uFoot));
  lit += uHitOn * (uHitCol * (ring * 0.75 + spot * 0.9) + vec3(1.0) * spot * spot * 0.8);

  gl_FragColor = vec4(lit, 1.0);
}`;
