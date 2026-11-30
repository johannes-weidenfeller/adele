// Ours-vs-baseline divider slider over pixel-aligned mesh renders.
// Data: static/results/data.js (tools/render_results.py --merge).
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
  const left = stage.querySelector('.comparison-left');
  const right = stage.querySelector('.comparison-right');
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

  function load(img, src) {
    return new Promise(resolve => {
      if (!src) { img.hidden = true; return resolve(true); }
      img.hidden = false;
      if (img.getAttribute('src') === src && img.complete) return resolve(true);
      const next = new Image();
      next.onload = () => { img.src = src; resolve(true); };
      next.onerror = () => resolve(false);
      next.src = src;
    });
  }

  const hasColors = key => state.scene.colored.includes(key);

  async function show() {
    const version = ++generation;
    const { view, mode, scene } = state;
    const base = `static/results/${scene.id}/${view.id}/`;
    stage.style.aspectRatio = `${view.w} / ${view.h}`;
    stage.style.maxWidth = `calc(75vh * ${view.w / view.h})`;
    const leftOk = mode !== 'colored' || hasColors('ours');
    const rightOk = state.method === 'gt' || mode !== 'colored' || hasColors(state.method);
    const leftSrc = leftOk ? base + `ours_${mode}.webp` : null;
    const rightSrc = !rightOk ? null : base + (state.method === 'gt' ? 'gt.webp' : `${state.method}_${mode}.webp`);
    missLeft.hidden = leftOk;
    missRight.hidden = rightOk;
    missRight.textContent = `${name(state.method)} mesh has no vertex colors`;
    status.textContent = '';
    const timer = setTimeout(() => { if (version === generation) status.textContent = 'Loading images…'; }, 250);
    const ok = await Promise.all([load(left, leftSrc), load(right, rightSrc)]);
    clearTimeout(timer);
    if (version !== generation) return;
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

  function selectScene(scene, b) {
    state.scene = scene;
    pressed(scenePicker, b);
    viewPicker.replaceChildren(...scene.views.map((view, i) => {
      const vb = button('', () => selectView(view, vb));
      vb.setAttribute('aria-label', `View ${i + 1}`);
      vb.title = `View ${i + 1}`;
      const img = document.createElement('img');
      img.src = `static/results/${scene.id}/${view.id}/thumb.webp`;
      img.alt = '';
      img.loading = 'lazy';
      vb.append(img);
      return vb;
    }));
    selectView(scene.views[0], viewPicker.children[0]);
  }

  function selectDataset(dataset, b) {
    state.dataset = dataset;
    for (const t of datasetTabs.children) t.setAttribute('aria-selected', t === b ? 'true' : 'false');
    scenePicker.replaceChildren(...dataset.scenes.map(scene => {
      const sb = button(scene.name, () => selectScene(scene, sb));
      return sb;
    }));
    selectScene(dataset.scenes[0], scenePicker.children[0]);
  }

  data.datasets = data.datasets.filter(d => d.scenes.length);
  datasetTabs.replaceChildren(...data.datasets.map(dataset => {
    const b = button(`${dataset.name} (${dataset.scenes.length})`, () => selectDataset(dataset, b));
    b.setAttribute('role', 'tab');
    return b;
  }));

  method.addEventListener('change', () => { state.method = method.value; show(); });
  for (const b of modeButtons) {
    b.addEventListener('click', () => {
      state.mode = b.dataset.mode;
      pressed(modeBox, b);
      show();
    });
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

  selectDataset(data.datasets[0], datasetTabs.children[0]);
}
