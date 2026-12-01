// Depth-offset sampling along one camera ray (paper Fig. 10, left), drawn as SVG.
// Opacity along the ray: Psi(t) = 1 / (1 + exp(-(t - t0) / w)), a sigmoid of the signed
// distance with width w (1 / (sigma |n.d|) in the paper). N samples sit at the inverse of Psi
// at the interval midpoints alpha_i = (i + 0.5) / N, so they cluster around the surface t0.
// buildSVG({ width, n }) -> svg string (pure, also used by node checks). Colours come from
// the .rf-* classes in style.css (theme tokens).
(function (root) {
  const VB = { w: 600, h: 540 };
  const X0 = 74, X1 = 566;            // plot: y axis at X0, t axis to X1
  const Y0 = 252, YTOP = 62;          // opacity 0 at Y0, opacity 1 at YTOP
  const TMIN = -4.4, TMAX = 4.6;      // t range of the plot (t0 = 0)
  const tx = t => X0 + (t - TMIN) / (TMAX - TMIN) * (X1 - X0);
  const oy = a => Y0 - a * (Y0 - YTOP);
  const psi = (t, w) => 1 / (1 + Math.exp(-t / w));
  // camera ray, rising slightly to the right as in the paper
  const RAY = { x0: 92, y0: 458, x1: 586, y1: 384 };
  const slope = (RAY.y1 - RAY.y0) / (RAY.x1 - RAY.x0);
  const ry = x => RAY.y0 + (x - RAY.x0) * slope;
  const P0 = { x: tx(0), y: ry(tx(0)) };   // where the ray meets the mesh

  const f = v => (Math.round(v * 10) / 10).toString();

  // Mesh surface as a curved sheet (paper Fig. 10): a wavy patch standing across the ray,
  // seen slightly from the side. patchXY(u, v) maps sheet coordinates u (across, 0..1) and
  // v (down, 0..1) to the screen; the point (UC, VC) is pinned to P0 so the ray pierces the
  // sheet exactly where the opacity curve passes 0.5.
  const NU = 9, NV = 14, UC = 0.42, VC = 0.5;
  function rawXY(u, v) {
    const s = u - 0.5;
    const half = 56 - 16 * v;                                  // narrower towards the bottom
    const cx = 12 * Math.sin(Math.PI * (1.7 * v - 0.25));      // S-shaped spine
    const fold = 0.22 * Math.sin(2 * Math.PI * (1.1 * s) + 2.6 * v + 0.4);   // ripple across
    const x = cx + half * (2 * s + fold);
    const y = 148 * v + 34 * s + 16 * Math.sin(Math.PI * u) * (1 - v) * (v < 0.15 ? 1 - v / 0.15 : 0)
      - 10 * Math.cos(Math.PI * s);                           // top edge bows upwards
    return [x, y];
  }
  const C0 = rawXY(UC, VC);
  const patchXY = (u, v) => { const p = rawXY(u, v); return [p[0] - C0[0] + P0.x, p[1] - C0[1] + P0.y]; };
  // shading: compressed columns (sheet turning away) are darker
  function shade(u, v) {
    const e = 1e-3, a = patchXY(u - e, v), b = patchXY(u + e, v);
    const stretch = Math.hypot(b[0] - a[0], b[1] - a[1]) / (2 * e) / (2 * (56 - 16 * v));
    return Math.max(0, Math.min(1, 1.15 - stretch));
  }
  function patchSVG() {
    const o = [];
    const P = (u, v) => { const p = patchXY(u, v); return f(p[0]) + ' ' + f(p[1]); };
    // silhouette
    const out = [];
    for (let i = 0; i <= 24; i++) out.push(P(i / 24, 0));
    for (let j = 1; j <= 24; j++) out.push(P(1, j / 24));
    for (let i = 23; i >= 0; i--) out.push(P(i / 24, 1));
    for (let j = 23; j > 0; j--) out.push(P(0, j / 24));
    const sil = 'M' + out.join('L') + 'Z';
    o.push(`<path class="rf-patch" d="${sil}"/>`);
    // shading strips
    const SU = 24, SV = 28;
    for (let i = 0; i < SU; i++) for (let j = 0; j < SV; j++) {
      const a = shade((i + 0.5) / SU, (j + 0.5) / SV);
      if (a < 0.03) continue;
      const u0 = i / SU, u1 = (i + 1) / SU, v0 = j / SV, v1 = (j + 1) / SV;
      o.push(`<path class="rf-patch-shade" fill-opacity="${(0.6 * a).toFixed(2)}" d="M${P(u0, v0)}L${P(u1, v0)}L${P(u1, v1)}L${P(u0, v1)}Z"/>`);
    }
    // triangle-mesh grid: rows, columns and one diagonal per cell
    const lines = [];
    const poly = pts => 'M' + pts.join('L');
    for (let j = 1; j < NV; j++) { const pts = []; for (let k = 0; k <= 24; k++) pts.push(P(k / 24, j / NV)); lines.push(poly(pts)); }
    for (let i = 1; i < NU; i++) { const pts = []; for (let k = 0; k <= 28; k++) pts.push(P(i / NU, k / 28)); lines.push(poly(pts)); }
    for (let i = 0; i < NU; i++) for (let j = 0; j < NV; j++) lines.push(`M${P(i / NU, j / NV)}L${P((i + 1) / NU, (j + 1) / NV)}`);
    o.push(`<path class="rf-patch-grid" d="${lines.join('')}"/>`);
    o.push(`<path class="rf-patch-edge" d="${sil}"/>`);
    return o.join('\n');
  }

  function buildSVG(opts) {
    const w = opts.width, n = opts.n;
    const o = [];
    o.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${VB.w} ${VB.h}" class="ray-svg">`);
    // opacity band along the ray: the ray turns opaque where it enters the surface
    const stops = [];
    for (let i = 0; i <= 40; i++) {
      const x = RAY.x0 + (RAY.x1 - RAY.x0) * i / 40;
      const t = TMIN + (x - X0) / (X1 - X0) * (TMAX - TMIN);
      stops.push(`<stop offset="${(i / 40).toFixed(3)}" stop-opacity="${(0.55 * psi(t, w)).toFixed(3)}"/>`);
    }
    o.push(`<defs><linearGradient id="rf-band" gradientUnits="userSpaceOnUse" x1="${RAY.x0}" y1="${RAY.y0}" x2="${RAY.x1}" y2="${RAY.y1}">${stops.join('')}</linearGradient></defs>`);

    // axes
    o.push(`<path class="rf-axis" d="M${X0} ${Y0 + 1}V${YTOP - 30}M${X0 - 1} ${Y0}H${X1 + 8}"/>`);
    o.push(`<path class="rf-arrow" d="M${X0} ${YTOP - 40}l-7 14h14zM${X1 + 18} ${Y0}l-14 -7v14z"/>`);
    o.push(`<path class="rf-tick" d="M${X0 - 6} ${YTOP}H${X0}M${f(P0.x)} ${Y0}v7"/>`);

    // opacity curve
    const pts = [];
    for (let i = 0; i <= 120; i++) {
      const t = TMIN + (TMAX - TMIN) * i / 120;
      pts.push(f(tx(t)) + ',' + f(oy(psi(t, w))));
    }

    // samples: inverse sampling at the interval midpoints
    const samples = [];
    for (let i = 0; i < n; i++) {
      const a = (i + 0.5) / n;
      const t = w * Math.log(a / (1 - a));
      samples.push({ x: tx(t), y: oy(a) });
    }
    for (const s of samples) {
      o.push(`<path class="rf-guide rf-guide-h" d="M${X0} ${f(s.y)}H${f(s.x)}"/>`);
      o.push(`<path class="rf-guide" d="M${f(s.x)} ${f(s.y)}V${f(ry(s.x))}"/>`);
    }
    o.push(`<polyline class="rf-curve" points="${pts.join(' ')}"/>`);
    o.push(`<text class="rf-label rf-small" x="${X0 - 12}" y="${YTOP + 6}" text-anchor="end">1</text>`);
    o.push(`<text class="rf-label rf-small" x="${X0 - 12}" y="${Y0 + 6}" text-anchor="end">0</text>`);
    o.push(`<text class="rf-label" x="${X0 + 14}" y="${YTOP - 30}">Opacity</text>`);
    // the curve's formula (paper Eq. for Psi), in the empty area below the curve's upper branch
    o.push('<g class="rf-formula" aria-hidden="true">'
      + '<text class="rf-label rf-math rf-halo" x="468" y="192" text-anchor="end"><tspan font-style="italic">Ψ</tspan>(<tspan font-style="italic">t</tspan>) =</text>'
      + '<text class="rf-label rf-math rf-halo" x="520" y="177" text-anchor="middle">1</text>'
      + '<path class="rf-frac" d="M476 185.5H564"/>'
      + '<text class="rf-label rf-math rf-halo" x="520" y="211" text-anchor="middle">1 + <tspan font-style="italic">e</tspan>'
      + '<tspan class="rf-math-small" dy="-9" font-style="italic">σ f</tspan><tspan class="rf-math-small">(</tspan><tspan class="rf-math-small" font-style="italic">t</tspan><tspan class="rf-math-small">)</tspan></text>'
      + '</g>');
    o.push(`<text class="rf-label rf-muted rf-small rf-halo" x="${X1 + 18}" y="${Y0 + 30}" text-anchor="end">depth along the ray</text>`);
    o.push(`<text class="rf-label rf-muted rf-small rf-halo" x="${f(P0.x)}" y="${Y0 + 30}" text-anchor="middle">surface</text>`);

    // camera ray: the part behind the sheet (from the crossing on) is drawn first, then the
    // sheet, then the part in front of it (camera to crossing)
    o.push(`<path class="rf-band" stroke="url(#rf-band)" d="M${f(P0.x)} ${f(P0.y)}L${RAY.x1 - 14} ${f(ry(RAY.x1 - 14))}"/>`);
    o.push(`<path class="rf-ray" d="M${f(P0.x)} ${f(P0.y)}L${RAY.x1 - 10} ${f(ry(RAY.x1 - 10))}"/>`);
    o.push(patchSVG());
    o.push(`<path class="rf-band" stroke="url(#rf-band)" d="M${f(P0.x - 160)} ${f(ry(P0.x - 160))}L${f(P0.x)} ${f(P0.y)}"/>`);
    o.push(`<path class="rf-ray" d="M${RAY.x0} ${RAY.y0}L${f(P0.x)} ${f(P0.y)}"/>`);
    const ang = Math.atan(slope) * 180 / Math.PI;
    o.push(`<path class="rf-arrowhead" transform="translate(${RAY.x1 + 8} ${f(ry(RAY.x1 + 8))}) rotate(${f(ang)})" d="M0 0l-18 -8v16z"/>`);
    o.push(`<g class="rf-cam" transform="translate(52 ${f(ry(52))}) rotate(${f(ang)})"><rect x="-44" y="-17" width="42" height="34" rx="7"/><path d="M-2 -6L18 -17V17L-2 6z"/></g>`);
    o.push(`<text class="rf-label rf-halo" x="${RAY.x1}" y="${f(ry(RAY.x1) + 40)}" text-anchor="end">Camera ray</text>`);
    o.push(`<text class="rf-label rf-small rf-halo" x="${f(P0.x + 50)}" y="${f(P0.y + 78)}">Mesh surface</text>`);

    // sample points on the curve and on the ray
    for (const s of samples) {
      o.push(`<circle class="rf-pt" cx="${f(s.x)}" cy="${f(s.y)}" r="7.5"/>`);
      o.push(`<circle class="rf-raypt" cx="${f(s.x)}" cy="${f(ry(s.x))}" r="7.5"/>`);
    }
    o.push('</svg>');
    return o.join('\n');
  }

  const api = { buildSVG, psi };
  if (typeof module !== 'undefined') { module.exports = api; return; }
  root.RayFig = api;

  // ---------- page wiring ----------
  const holder = document.getElementById('ray-figure');
  if (!holder) return;
  const width = document.getElementById('ray-width');
  const nBox = document.getElementById('ray-n');
  const nButtons = [...nBox.querySelectorAll('button')];
  const state = { width: +width.value, n: 5 };
  const canvas = holder.querySelector('.ray-plot');
  function draw() {
    canvas.innerHTML = buildSVG(state);
    const svg = canvas.querySelector('svg');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', `Opacity rising along a camera ray as a sigmoid around the mesh surface, with ${state.n} sample${state.n > 1 ? 's' : ''} placed at equal steps in opacity and projected down onto the ray.`);
    width.setAttribute('aria-valuetext', state.width < 0.5 ? 'narrow' : state.width < 1 ? 'medium' : 'wide');
  }
  width.addEventListener('input', () => { state.width = +width.value; draw(); });
  nButtons.forEach(b => b.addEventListener('click', () => {
    state.n = +b.dataset.n;
    nButtons.forEach(x => x.setAttribute('aria-pressed', x === b ? 'true' : 'false'));
    draw();
  }));
  holder.classList.add('is-live');
  draw();
})(this);
