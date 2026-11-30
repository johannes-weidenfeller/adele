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

  // Outline of the object (cross-section) as mesh vertices, top edge right to left, then
  // down through P0 and off the bottom. Straight edges between them read as a triangle mesh.
  const surface = [
    [640, 322], [600, 318], [560, 316], [520, 318], [480, 322], [440, 327], [400, 331], [364, 335],
    [334, 342], [312, 355], [301, 374], [303, 398], [P0.x, P0.y], [327, 450], [324, 477],
    [315, 503], [319, 528], [333, 552], [340, 600],
  ];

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

    // object: filled cross-section with a triangulated-looking outline
    const fill = 'M' + surface.map(p => f(p[0]) + ' ' + f(p[1])).join(' L') + ' L640 600 Z';
    o.push(`<path class="rf-solid" d="${fill}"/>`);
    o.push(`<polyline class="rf-surface" points="${surface.map(p => f(p[0]) + ',' + f(p[1])).join(' ')}"/>`);
    for (const p of surface) {
      if (p[0] < VB.w && p[1] < VB.h) o.push(`<circle class="rf-vert" cx="${f(p[0])}" cy="${f(p[1])}" r="2.6"/>`);
    }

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
    o.push(`<text class="rf-label rf-muted rf-small rf-halo" x="${X1 + 18}" y="${Y0 + 30}" text-anchor="end">depth along the ray</text>`);
    o.push(`<text class="rf-label rf-muted rf-small rf-halo" x="${f(P0.x)}" y="${Y0 + 30}" text-anchor="middle">surface</text>`);

    // camera ray with its opacity band, camera icon
    o.push(`<path class="rf-band" stroke="url(#rf-band)" d="M${f(P0.x - 160)} ${f(ry(P0.x - 160))}L${RAY.x1 - 14} ${f(ry(RAY.x1 - 14))}"/>`);
    o.push(`<path class="rf-ray" d="M${RAY.x0} ${RAY.y0}L${RAY.x1 - 10} ${f(ry(RAY.x1 - 10))}"/>`);
    const ang = Math.atan(slope) * 180 / Math.PI;
    o.push(`<path class="rf-arrowhead" transform="translate(${RAY.x1 + 8} ${f(ry(RAY.x1 + 8))}) rotate(${f(ang)})" d="M0 0l-18 -8v16z"/>`);
    o.push(`<g class="rf-cam" transform="translate(52 ${f(ry(52))}) rotate(${f(ang)})"><rect x="-44" y="-17" width="42" height="34" rx="7"/><path d="M-2 -6L18 -17V17L-2 6z"/></g>`);
    o.push(`<text class="rf-label rf-halo-solid" x="${RAY.x1}" y="${f(ry(RAY.x1) + 40)}" text-anchor="end">Camera ray</text>`);
    o.push(`<text class="rf-label rf-muted rf-small rf-halo" x="214" y="${f(ry(214) + 32)}" text-anchor="middle">SDF &gt; 0</text>`);
    o.push(`<text class="rf-label rf-muted rf-small rf-halo-solid" x="360" y="512">SDF &lt; 0</text>`);
    o.push(`<text class="rf-label rf-small rf-halo-solid" x="560" y="350" text-anchor="end">Mesh surface</text>`);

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
  const canvas = holder.querySelector('.ray-canvas');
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
