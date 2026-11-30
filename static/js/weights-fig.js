// Pure SVG builder for the ADELE weight-schedule poster figure.
// All coordinates and font sizes are in pt (1 SVG user unit = 1 pt; exported as width="Wpt" height="Hpt").
// buildSVG(S, imgs) -> {svg, W, H}. imgs = {vol:[{href,w,h}x4], mesh:[...]} (href may be a data URL).
// Shared by index.html (browser) and render_check.js (node), so what is checked is what is exported.
(function (root) {
  const FONT = "'Avenir Next', 'Avenir', 'Nunito Sans', sans-serif";

  const DEFAULTS = {
    W: 430, H: 450,                       // figure size in pt
    topPad: 2, rightPad: 4, bottomPad: 2,
    layoutMode: 'columns',                // 'columns' = label column left + three equal image slots; 'axis' = each stage above its iteration
    labelColW: 138,                       // width of the left label column (pt)
    plotX0: 20, plotW: 406,              // plot x offset (x of iteration 0) and width, pt
    xMax: 3400, plotH: 165, plotGap: 6, yMax: 1.15,
    // schedule: weights = startVal until rampStart, linear to end values at rampEnd, flat after
    rampStart: 1000, rampEnd: 3000, startVal: 0.5, meshEnd: 1.0, volEnd: 0.0,
    xTicks: '0,1000,2000,3000', yTicks: '1',
    imgScale: 1.0, rowGap: 2, clampImages: true,
    rowLabelPos: 'auto',                  // 'auto' = 'gap' if the labels fit there (Avenir Next width estimate), else 'above'; 'gap' = centred in the widest free gap of its row, 'above' = own band above the row, 'free' = only dx/dy from the left edge
    stages: [ { panel: 1, iter: 100, dx: 0 }, { panel: 2, iter: 1000, dx: 0 }, { panel: 4, iter: 3000, dx: 0 } ],
    meshColor: '#2f6db5', volColor: '#c0392b', lineW: 3.5, meshOnTop: true,
    axisColor: '#000000', axisW: 1, tickLen: 4, tickFont: 24, showXTickLabels: true, showYTickLabels: true,
    showConn: false, connColor: '#c4c4c4', connW: 0.75, connDash: '0', connTop: -2, connDot: 0, connVertical: false,
    halo: 0, haloColor: '#ffffff',          // white outline behind labels so connectors/curves are interrupted under text
    showPlot: true, showImages: true,
    showOpt: true, optColor: '#808080', optArrowW: 2.5, optHead: 9, optGap: 8, optArrowEnd: 0,   // grey 'Optimization:' + arrow above the stages; optArrowEnd = extra pt trimmed from the right end
    bg: 'white',
    texts: [
      { id: 'rowVol', text: 'Volumetric\nrendering', show: true, size: 24, color: '#000000', anchor: 'start', weight: 400, dx: 0, dy: 0 },
      { id: 'rowMesh', text: 'Mesh-based\nrendering', show: true, size: 24, color: '#000000', anchor: 'start', weight: 400, dx: 0, dy: 0 },
      { id: 'meshLabel', text: 'Mesh weight', show: true, size: 24, color: '#2f6db5', anchor: 'start', weight: 500, dx: 0, dy: 0 },
      { id: 'volLabel', text: 'Volumetric weight', show: true, size: 24, color: '#c0392b', anchor: 'start', weight: 500, dx: 0, dy: 0 },
      { id: 'optLabel', text: 'Optimization:', show: true, size: 24, color: '#808080', anchor: 'start', weight: 400, dx: 0, dy: 0 },
      { id: 'axisLabel', text: 'Iteration', show: true, size: 24, color: '#000000', anchor: 'middle', weight: 400, dx: 0, dy: 0 },
      { id: 'yLabel', text: 'Loss weight', show: false, size: 24, color: '#000000', anchor: 'middle', weight: 400, dx: 0, dy: 0 },
      { id: 'stage1', text: 'it. 100', show: false, size: 24, color: '#000000', anchor: 'middle', weight: 400, dx: 0, dy: 0 },
      { id: 'stage2', text: 'it. 1000', show: false, size: 24, color: '#000000', anchor: 'middle', weight: 400, dx: 0, dy: 0 },
      { id: 'stage3', text: 'it. 3000', show: false, size: 24, color: '#000000', anchor: 'middle', weight: 400, dx: 0, dy: 0 },
    ],
  };

  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const f = v => (Math.round(v * 100) / 100).toString();
  const nums = s => String(s).split(',').map(x => parseFloat(x)).filter(x => isFinite(x));
  const T = (S, id) => S.texts.find(t => t.id === id) || { show: false, size: 0, text: '' };
  const LH = 1.08;                       // line height (em) of multi-line labels

  function weight(S, it, end) {
    const t = Math.max(0, Math.min(1, (it - S.rampStart) / Math.max(1e-9, S.rampEnd - S.rampStart)));
    return S.startVal + (end - S.startVal) * t;
  }

  function layout(S, imgs) {
    const W = S.W, H = S.H, x1 = S.plotX0 + S.plotW, cols = S.layoutMode === 'columns';
    const X = it => S.plotX0 + it / S.xMax * (x1 - S.plotX0);
    const ax = T(S, 'axisLabel');
    const axH = ax.show ? ax.size * 1.12 : 0;
    const tickH = S.tickLen + (S.showXTickLabels ? S.tickFont * 1.02 : 0);
    const axisY = S.showPlot ? H - S.bottomPad - axH - tickH : H - S.bottomPad;
    const plotTop = axisY - (S.showPlot ? S.plotH : 0);
    const Y = v => axisY - v / S.yMax * S.plotH;
    // images fill what is left above the plot
    const band = r => (!cols && S.rowLabelPos === 'above' && T(S, r).show) ? T(S, r).size * LH * String(T(S, r).text).split('\n').length + 2 : 0;
    const bV = band('rowVol'), bM = band('rowMesh');
    const ob0 = (S.showOpt && T(S, 'optLabel').show) ? T(S, 'optLabel').size * 1.3 : 0;
    const avail = (S.showPlot ? plotTop - S.plotGap : H - S.bottomPad) - S.topPad - ob0 - bV - bM - S.rowGap;
    const arV = imgs.vol[0].h / imgs.vol[0].w, arM = imgs.mesh[0].h / imgs.mesh[0].w;
    const slot = (W - S.rightPad - S.labelColW) / S.stages.length;
    const imgW = Math.max(10, (cols ? Math.min(slot, avail / (arV + arM)) : avail / (arV + arM)) * S.imgScale);
    const hV = imgW * arV, hM = imgW * arM;
    const ob = (S.showOpt && T(S, 'optLabel').show) ? T(S, 'optLabel').size * 1.3 : 0;
    const yV = S.topPad + ob + bV, yM = yV + hV + S.rowGap + bM, imgBot = yM + hM;
    // image centre per stage (optionally pushed inside the figure)
    const cx = S.stages.map((st, i) => {
      let c = (cols ? S.labelColW + (i + 0.5) * slot : X(st.iter)) + (st.dx || 0);
      if (S.clampImages) c = Math.max(imgW / 2, Math.min(W - imgW / 2, c));
      return c;
    });
    return { ob, W, H, x1, X, Y, cols, imgW, hV, hM, yV, yM, bV, bM, imgBot, plotTop, axisY, cx, tickH };
  }

  // widest horizontal gap (between figure edges and the images of a row) -> its centre
  function gapCentre(S, L) { return gapOf(S, L).c; }
  function gapOf(S, L) {
    if (!S.showImages) return { c: S.W / 2, w: S.W };
    const iv = L.cx.map(c => [c - L.imgW / 2, c + L.imgW / 2]).sort((a, b) => a[0] - b[0]);
    let best = [0, 0], prev = 0;
    iv.forEach(([a, b]) => { if (a - prev > best[1] - best[0]) best = [prev, a]; prev = Math.max(prev, b); });
    if (S.W - prev > best[1] - best[0]) best = [prev, S.W];
    return { c: (best[0] + best[1]) / 2, w: best[1] - best[0] };
  }

  // default anchor point of every built-in text; user dx/dy are added. Third entry = centre block vertically.
  function anchors(S, L) {
    const g = gapCentre(S, L);
    const row = (id, y, h, b) => {
      const t = T(S, id);
      if (L.cols) return [2, y + h / 2, true];
      if (S.rowLabelPos === 'above') return [2, y - b + t.size * 0.82, false];
      if (S.rowLabelPos === 'free') return [0, y + h / 2, true];
      return [t.anchor === 'start' ? g - 50 : g, y + h / 2, true];
    };
    const m = T(S, 'meshLabel'), v = T(S, 'volLabel');
    return {
      rowVol: row('rowVol', L.yV, L.hV, L.bV), rowMesh: row('rowMesh', L.yM, L.hM, L.bM),
      // in the plot: mesh label in the top-left corner (above the blue line), vol label bottom-left just above the x axis
      meshLabel: [S.plotX0 + 6, L.plotTop + 0.75 * m.size],
      volLabel: [S.plotX0 + 4, L.Y(0) - 0.24 * v.size - 1],
      optLabel: [2, S.topPad + L.ob / 2, true],
      axisLabel: [(S.plotX0 + L.x1) / 2, L.axisY + L.tickH + T(S, 'axisLabel').size * 0.9],
      yLabel: [S.plotX0 - 28, L.plotTop + S.plotH / 2],
      stage1: [L.cx[0], L.yV + T(S, 'stage1').size * 0.8], stage2: [L.cx[1], L.yV + T(S, 'stage2').size * 0.8],
      stage3: [L.cx[2], L.yV + T(S, 'stage3').size * 0.8],
    };
  }

  function textEl(t, x, y, vcenter, extra, S) {
    const lines = String(t.text).split('\n');
    const lh = t.size * LH;
    const y0 = vcenter ? y - (lines.length - 1) * lh / 2 + t.size * 0.35 : y;
    const sp = lines.map((ln, i) => `<tspan x="${f(x)}" y="${f(y0 + i * lh)}">${esc(ln) || ' '}</tspan>`).join('');
    return `<text data-tid="${esc(t.id)}" font-family="${esc(FONT)}" font-size="${f(t.size)}" font-weight="${t.weight || 400}" fill="${esc(t.color)}"${S && S.halo > 0 && S.bg !== 'none' ? ` stroke="${esc(S.haloColor)}" stroke-width="${f(S.halo)}" stroke-linejoin="round" paint-order="stroke"` : ''} text-anchor="${t.anchor || 'start'}"${extra || ''}>${sp}</text>`;
  }

  function labelW(t) { return Math.max(...String(t.text).split('\n').map(l => l.length)) * 0.56 * t.size; }
  function buildSVG(S, imgs) {
    if (S.rowLabelPos === 'auto' && S.layoutMode !== 'columns') {
      const L0 = layout(Object.assign({}, S, { rowLabelPos: 'gap' }), imgs), g = gapOf(S, L0).w - 6;
      const fits = ['rowVol', 'rowMesh'].every(id => !T(S, id).show || labelW(T(S, id)) <= g);
      S = Object.assign({}, S, { rowLabelPos: fits ? 'gap' : 'above' });
    }
    if (S.rowLabelPos === 'above')   // one left-aligned line per row in the band mode
      S = Object.assign({}, S, { texts: S.texts.map(t => (t.id === 'rowVol' || t.id === 'rowMesh') ? Object.assign({}, t, { text: String(t.text).replace(/\s*\n\s*/g, ' '), anchor: 'start' }) : t) });
    const L = layout(S, imgs), A = anchors(S, L), o = [];
    const W = S.W, H = S.H;
    o.push(`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${f(W)}pt" height="${f(H)}pt" viewBox="0 0 ${f(W)} ${f(H)}">`);
    if (S.bg === 'white') o.push(`<rect x="0" y="0" width="${f(W)}" height="${f(H)}" fill="#ffffff"/>`);
    if (S.showConn && S.showImages && S.showPlot) {
      S.stages.forEach((st, i) => {
        const xa = L.X(st.iter), xi = S.connVertical ? xa : L.cx[i];
        o.push(`<line x1="${f(xi)}" y1="${f(L.imgBot + S.connTop)}" x2="${f(xa)}" y2="${f(L.axisY)}" stroke="${S.connColor}" stroke-width="${S.connW}" stroke-dasharray="${S.connDash}" stroke-linecap="round"/>`);
        if (S.connDot > 0) o.push(`<circle cx="${f(xa)}" cy="${f(L.axisY)}" r="${S.connDot}" fill="${S.connColor}"/>`);
      });
    }
    if (S.showImages) {
      S.stages.forEach((st, i) => {
        [['vol', L.yV, L.hV], ['mesh', L.yM, L.hM]].forEach(([r, y, h]) => {
          const p = imgs[r][st.panel - 1];
          o.push(`<image x="${f(L.cx[i] - L.imgW / 2)}" y="${f(y)}" width="${f(L.imgW)}" height="${f(h)}" preserveAspectRatio="xMidYMid meet" href="${p.href}" xlink:href="${p.href}"/>`);
        });
      });
    }
    if (S.showOpt && T(S, 'optLabel').show) {
      const t = T(S, 'optLabel'), yc = S.topPad + L.ob / 2 + (t.dy || 0);
      const xa = 2 + (t.dx || 0) + String(t.text).length * 0.47 * t.size + S.optGap, xb = W - S.rightPad - S.optArrowEnd, hd = S.optHead;
      o.push(`<line x1="${f(xa)}" y1="${f(yc)}" x2="${f(xb - hd * 0.8)}" y2="${f(yc)}" stroke="${S.optColor}" stroke-width="${S.optArrowW}"/>`);
      o.push(`<polygon points="${f(xb)},${f(yc)} ${f(xb - hd * 1.3)},${f(yc - hd * 0.6)} ${f(xb - hd * 1.3)},${f(yc + hd * 0.6)}" fill="${S.optColor}"/>`);
    }
    if (S.showPlot) {
      const x0 = S.plotX0, x1 = L.x1, ay = L.axisY;
      const pts = end => [0, S.rampStart, S.rampEnd, S.xMax].map(it => `${f(L.X(it))},${f(L.Y(weight(S, it, end)))}`).join(' ');
      const vol = `<polyline points="${pts(S.volEnd)}" fill="none" stroke="${S.volColor}" stroke-width="${S.lineW}" stroke-linejoin="round" stroke-linecap="butt"/>`;
      const mesh = `<polyline points="${pts(S.meshEnd)}" fill="none" stroke="${S.meshColor}" stroke-width="${S.lineW}" stroke-linejoin="round" stroke-linecap="butt"/>`;
      o.push(S.meshOnTop ? vol + mesh : mesh + vol);
      o.push(`<line x1="${f(x0)}" y1="${f(ay)}" x2="${f(x1)}" y2="${f(ay)}" stroke="${S.axisColor}" stroke-width="${S.axisW}"/>`);
      o.push(`<line x1="${f(x0)}" y1="${f(ay + S.tickLen * 0.6)}" x2="${f(x0)}" y2="${f(L.plotTop)}" stroke="${S.axisColor}" stroke-width="${S.axisW}"/>`);
      nums(S.xTicks).forEach(t => {
        const x = L.X(t);
        if (t !== 0) o.push(`<line x1="${f(x)}" y1="${f(ay)}" x2="${f(x)}" y2="${f(ay + S.tickLen)}" stroke="${S.axisColor}" stroke-width="${S.axisW}"/>`);
        if (S.showXTickLabels) o.push(textEl({ id: 'xt' + t, text: String(t), size: S.tickFont, color: S.axisColor, anchor: 'middle' }, x, ay + S.tickLen + S.tickFont * 0.82));
      });
      nums(S.yTicks).forEach(t => {
        const y = L.Y(t);
        o.push(`<line x1="${f(x0 - S.tickLen)}" y1="${f(y)}" x2="${f(x0)}" y2="${f(y)}" stroke="${S.axisColor}" stroke-width="${S.axisW}"/>`);
        if (S.showYTickLabels) o.push(textEl({ id: 'yt' + t, text: String(t), size: S.tickFont, color: S.axisColor, anchor: 'end' }, x0 - S.tickLen - 3, y + S.tickFont * 0.35));
      });
    }
    S.texts.forEach(t => {
      if (!t.show) return;
      let x, y, vc = false;
      if (t.custom) { x = t.x; y = t.y; } else { const a = A[t.id]; if (!a) return; x = a[0]; y = a[1]; vc = !!a[2]; }
      x += t.dx || 0; y += t.dy || 0;
      const rot = t.id === 'yLabel' ? ` transform="rotate(-90 ${f(x)} ${f(y)})"` : '';
      o.push(textEl(t, x, y, vc, rot + ' style="cursor:move"', S));
    });
    o.push('</svg>');
    return { svg: o.join('\n'), W, H };
  }

  const api = { DEFAULTS, buildSVG, weight, FONT };
  if (typeof module !== 'undefined') module.exports = api; else root.WFig = api;
})(this);
