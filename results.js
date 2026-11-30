// Ours-vs-baseline divider slider over pixel-aligned mesh renders.
// Data: static/results/data.js (tools/render_results.py --merge).
// Loading: nothing is fetched before the section comes near the screen. Then only the two
// images on show are loaded, with the view's small thumbnail as a blurred stand-in. When the
// browser is idle, the other views of the scene and the first view of the next scene are
// fetched for the current baseline and shading only, and a button's target is fetched on hover.
{
  const data = window.ADELE_RESULTS;
  const root = document.querySelector('#results');
  const datasetTabs = root.querySelector('#dataset-tabs');
  const scenePicker = root.querySelector('#scene-selector');
  const viewPicker = root.querySelector('#view-selector');
  const method = root.querySelector('#compare-method');
  const modeBox = root.querySelector('#render-mode');
  const modeButtons = [...modeBox.querySelectorAll('button')];
  const stage = root.querySelector('.comparison-stage');
  const caption = root.querySelector('.comparison-caption');
  const left = stage.querySelector('.comparison-left');
  const right = stage.querySelector('.comparison-right');
  const placeholder = stage.querySelector('.comparison-placeholder');
  const missLeft = stage.querySelector('.comparison-missing.left');
  const missRight = stage.querySelector('.comparison-missing.right');
  const rightTag = stage.querySelector('.comparison-tag.right');
  const range = stage.querySelector('input');
  const divider = stage.querySelector('.comparison-rule');
  const status = root.querySelector('.comparison-status');
  const cap = {
    oursScore: root.querySelector('#cap-ours-score'),
    oursTris: root.querySelector('#cap-ours-tris'),
    metric: root.querySelector('#cap-metric'),
    detail: root.querySelector('#cap-detail'),
    name: root.querySelector('#cap-right-name'),
    score: root.querySelector('#cap-right-score'),
    tris: root.querySelector('#cap-right-tris'),
  };
  const MODE_NAME = { normal: 'Normals', shaded: 'Shaded', colored: 'Vertex colors' };

  const state = { dataset: null, scene: null, view: null, method: 'pgsr', mode: 'normal' };
  let generation = 0;
  let live = false;           // true once the section is near the screen

  const name = key => (key === 'gt' ? 'Input image' : data.methods[key] || key);

  function triangles(key) {
    const n = state.scene.triangles[key];
    if (!n) return '';
    return (n >= 1e6 ? (n / 1e6).toFixed(2) + ' M' : Math.round(n / 1e3) + ' k') + ' triangles';
  }

  function score(key) {
    const metric = data.metrics[state.dataset.id];
    const v = state.scene.scores[key];
    const text = v == null ? 'n/a' : `${v} ${metric.unit}`;
    const note = state.scene.notes && state.scene.notes[key];
    return note ? `${text} (${note})` : text;
  }

  function pressed(container, active) {
    for (const b of container.children) b.setAttribute('aria-pressed', b === active ? 'true' : 'false');
  }

  function button(label, onClick) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.addEventListener('click', onClick);
    return b;
  }

  // ---------- image cache: one decoded Image per URL, shared by display and prefetch ----------
  const cache = new Map();    // url -> Promise<boolean>
  const ready = new Set();    // urls that finished loading
  function fetchImage(src) {
    if (!src) return Promise.resolve(true);
    if (!cache.has(src)) {
      const img = new Image();
      img.decoding = 'async';
      const p = new Promise(resolve => {
        img.onload = () => {
          const done = () => { ready.add(src); resolve(true); };
          img.decode ? img.decode().then(done, done) : done();
        };
        img.onerror = () => { cache.delete(src); resolve(false); };
      });
      img.src = src;
      cache.set(src, p);
    }
    return cache.get(src);
  }

  const hasColors = (scene, key) => scene.colored.includes(key);

  // The two image URLs for a scene / view / baseline / shading (null where there is nothing to show).
  function sources(scene, view, key, mode) {
    const base = `static/results/${scene.id}/${view.id}/`;
    const leftOk = mode !== 'colored' || hasColors(scene, 'ours');
    const rightOk = key === 'gt' || mode !== 'colored' || hasColors(scene, key);
    const rightKey = view.methods.includes(key) || key === 'gt' ? key : view.methods[0];
    return {
      left: leftOk ? base + `ours_${mode}.webp` : null,
      right: !rightOk ? null : base + (rightKey === 'gt' ? 'gt.webp' : `${rightKey}_${mode}.webp`),
      thumb: base + 'thumb.webp',
      leftOk, rightOk,
    };
  }

  function prefetch(scene, view, key = state.method, mode = state.mode) {
    if (!live || !scene || !view) return;
    const s = sources(scene, view, key, mode);
    fetchImage(s.left);
    fetchImage(s.right);
  }

  // Neighbours, when the browser has nothing else to do.
  const idle = window.requestIdleCallback || (fn => setTimeout(fn, 400));
  function prefetchNeighbours() {
    const { dataset, scene } = state;
    idle(() => {
      for (const v of scene.views) prefetch(scene, v);
      const next = dataset.scenes[(dataset.scenes.indexOf(scene) + 1) % dataset.scenes.length];
      if (next !== scene) {
        prefetch(next, next.views[0]);
        next.views.forEach(v => fetchImage(`static/results/${next.id}/${v.id}/thumb.webp`));
      }
    });
  }

  let shownView = null;       // scene/view whose images are on the stage

  async function show() {
    const { view, mode, scene } = state;
    stage.style.aspectRatio = `${view.w} / ${view.h}`;
    stage.style.maxWidth = `calc(75vh * ${view.w / view.h})`;
    // keep the score caption under the image, not spread over the full figure width
    caption.style.maxWidth = `max(26rem, calc(75vh * ${view.w / view.h}))`;
    if (!live) return;
    const version = ++generation;
    const s = sources(scene, view, state.method, mode);
    missLeft.hidden = s.leftOk;
    missRight.hidden = s.rightOk;
    missRight.textContent = `${name(state.method)} mesh has no vertex colors`;
    status.textContent = '';

    const viewKey = `${scene.id}/${view.id}`;
    const instant = [s.left, s.right].every(u => !u || ready.has(u));
    if (!instant && shownView !== viewKey) {
      // blurred thumbnail of the new view while the full images load (same view: keep the old pair)
      placeholder.src = s.thumb;
      placeholder.hidden = false;
      left.hidden = right.hidden = true;
    }
    const timer = setTimeout(() => { if (version === generation) status.textContent = 'Loading images…'; }, 600);
    const ok = await Promise.all([fetchImage(s.left), fetchImage(s.right)]);
    clearTimeout(timer);
    if (version !== generation) return;
    for (const [img, src] of [[left, s.left], [right, s.right]]) {
      if (src && img.getAttribute('src') !== src) img.src = src;
      img.hidden = !src;
    }
    placeholder.hidden = true;
    shownView = viewKey;
    status.textContent = ok.every(Boolean) ? '' : 'Some images could not be loaded.';
    rightTag.textContent = name(state.method);
    range.setAttribute('aria-valuetext', `${range.value} percent ADELE`);
    // caption bar, as in the Jojo4D 3D comparison
    const metric = data.metrics[state.dataset.id];
    cap.metric.textContent = `${metric.name} ${metric.better === 'lower' ? '↓' : '↑'}`;
    cap.detail.textContent = [state.dataset.name, scene.name, `view ${scene.views.indexOf(view) + 1}`,
      state.method === 'gt' ? null : MODE_NAME[mode]].filter(Boolean).join(' · ');
    cap.oursScore.textContent = score('ours');
    cap.oursTris.textContent = triangles('ours');
    cap.name.textContent = name(state.method);
    cap.score.textContent = state.method === 'gt' ? 'Reference photo' : score(state.method);
    cap.tris.textContent = state.method === 'gt' ? '' : triangles(state.method);
    prefetchNeighbours();
  }

  function fillMethods() {
    const options = state.view.methods.map(key => new Option(name(key), key));
    options.push(new Option('Input image', 'gt'));
    method.replaceChildren(...options);
    const keys = options.map(o => o.value);
    if (!keys.includes(state.method)) state.method = keys[0];
    method.value = state.method;
  }

  function selectView(view, b) {
    state.view = view;
    pressed(viewPicker, b);
    fillMethods();
    show();
  }

  function thumbs() {
    if (!live) return;
    for (const img of viewPicker.querySelectorAll('img[data-src]')) {
      img.src = img.dataset.src;
      img.removeAttribute('data-src');
    }
  }

  function selectScene(scene, b) {
    state.scene = scene;
    pressed(scenePicker, b);
    viewPicker.replaceChildren(...scene.views.map((view, i) => {
      const vb = button('', () => selectView(view, vb));
      vb.setAttribute('aria-label', `View ${i + 1}`);
      vb.title = `View ${i + 1}`;
      vb.addEventListener('pointerenter', () => prefetch(scene, view));
      vb.addEventListener('focus', () => prefetch(scene, view));
      const img = document.createElement('img');
      img.dataset.src = `static/results/${scene.id}/${view.id}/thumb.webp`;
      img.alt = '';
      img.decoding = 'async';
      img.width = 112;
      img.height = 112;
      vb.append(img);
      return vb;
    }));
    thumbs();
    selectView(scene.views[0], viewPicker.children[0]);
  }

  function selectDataset(dataset, b) {
    state.dataset = dataset;
    for (const t of datasetTabs.children) t.setAttribute('aria-selected', t === b ? 'true' : 'false');
    scenePicker.replaceChildren(...dataset.scenes.map(scene => {
      const sb = button(scene.name, () => selectScene(scene, sb));
      sb.addEventListener('pointerenter', () => prefetch(scene, scene.views[0]));
      sb.addEventListener('focus', () => prefetch(scene, scene.views[0]));
      return sb;
    }));
    selectScene(dataset.scenes[0], scenePicker.children[0]);
  }

  data.datasets = data.datasets.filter(d => d.scenes.length);
  datasetTabs.replaceChildren(...data.datasets.map(dataset => {
    const b = button(`${dataset.name} (${dataset.scenes.length})`, () => selectDataset(dataset, b));
    b.setAttribute('role', 'tab');
    b.addEventListener('pointerenter', () => prefetch(dataset.scenes[0], dataset.scenes[0].views[0]));
    return b;
  }));

  method.addEventListener('change', () => { state.method = method.value; show(); });
  for (const b of modeButtons) {
    b.addEventListener('click', () => {
      state.mode = b.dataset.mode;
      pressed(modeBox, b);
      show();
    });
    b.addEventListener('pointerenter', () => prefetch(state.scene, state.view, state.method, b.dataset.mode));
  }

  // Divider: native range for keyboards and assistive technology, pointer drag on the stage.
  range.addEventListener('input', () => {
    stage.style.setProperty('--split', range.value + '%');
    range.setAttribute('aria-valuetext', `${range.value} percent ADELE`);
  });
  let dragId = null;
  function moveDivider(event) {
    if (event.pointerId !== dragId) return;
    const box = stage.getBoundingClientRect();
    range.value = Math.round(Math.max(0, Math.min(1, (event.clientX - box.left) / box.width)) * 100);
    range.dispatchEvent(new Event('input'));
  }
  stage.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    if (event.pointerType === 'touch' && !event.target.closest('.comparison-rule')) return;
    event.preventDefault();
    dragId = event.pointerId;
    stage.setPointerCapture(dragId);
    moveDivider(event);
  });
  window.addEventListener('pointermove', moveDivider, true);
  function endDrag(event) {
    if (event.pointerId === dragId) dragId = null;
  }
  window.addEventListener('pointerup', endDrag, true);
  window.addEventListener('pointercancel', endDrag, true);
  divider.addEventListener('dblclick', () => { range.value = 50; range.dispatchEvent(new Event('input')); });

  // Controls and captions are built right away, images only once the section is near.
  selectDataset(data.datasets[0], datasetTabs.children[0]);
  function goLive() {
    if (live) return;
    live = true;
    thumbs();
    show();
  }
  if ('IntersectionObserver' in window) {
    const near = new IntersectionObserver(entries => {
      if (entries.some(e => e.isIntersecting)) { near.disconnect(); goLive(); }
    }, { rootMargin: '600px 0px' });
    near.observe(root);
  } else {
    goLive();
  }
}
