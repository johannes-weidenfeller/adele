// Tab switchers (key components, quantitative tables), the theme toggle, the looping clips
// with their play/pause + scrub controls, and the hybrid clip (schedule figure as fallback).
{
  function tabs(root) {
    const buttons = [...root.querySelectorAll('[role="tab"]')];
    function select(button, focus) {
      for (const b of buttons) {
        const on = b === button;
        b.setAttribute('aria-selected', on ? 'true' : 'false');
        b.tabIndex = on ? 0 : -1;
        document.getElementById(b.getAttribute('aria-controls')).hidden = !on;
      }
      if (focus) button.focus();
    }
    buttons.forEach((button, i) => {
      button.addEventListener('click', () => select(button, false));
      button.addEventListener('keydown', event => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (!step) return;
        event.preventDefault();
        select(buttons[(i + step + buttons.length) % buttons.length], true);
      });
    });
    select(buttons.find(b => b.getAttribute('aria-selected') === 'true') || buttons[0], false);
  }
  document.querySelectorAll('[data-tabs]').forEach(tabs);

  // Loss-weight schedule with the volumetric / mesh progression (poster figure builder).
  // Only shown when the hybrid clip is missing.
  function buildWeightsFigure() {
    const holder = document.querySelector('#weights-figure');
    if (!holder || !window.WFig || holder.querySelector('svg')) return;
    const panel = (row, i, w, h) => ({ href: `static/components/${row}-stage${i}.webp`, w, h });
    const imgs = {
      vol: [1, 2, 3, 4].map(i => panel('vol', i, 420, 370)),
      mesh: [1, 2, 3, 4].map(i => panel('mesh', i, 420, 386)),
    };
    const settings = JSON.parse(JSON.stringify(window.WFig.DEFAULTS));
    settings.bg = 'none';
    settings.showOpt = false;             // the 'Optimization:' arrow ran into its label in fallback fonts
    settings.texts.find(t => t.id === 'optLabel').show = false;
    const { svg } = window.WFig.buildSVG(settings, imgs);
    holder.insertAdjacentHTML('afterbegin', svg);
    const node = holder.querySelector('svg');
    node.removeAttribute('width');
    node.removeAttribute('height');
    node.setAttribute('role', 'img');
    node.setAttribute('aria-label', 'Renderings of a Lego scene early, midway and late in training for volumetric and mesh-based rendering, above a plot in which the volumetric loss weight falls to zero while the mesh weight rises to one between iterations 1000 and 3000.');
    node.querySelectorAll('[style]').forEach(el => el.removeAttribute('style'));
  }

  // Theme: light unless the header toggle chose dark (saved in localStorage).
  // Clips carry a light (white backdrop) and a dark (black backdrop) variant.
  const root = document.documentElement;
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  const toggle = document.getElementById('theme-toggle');
  const clips = [];
  const onScreen = new Set();
  const effective = () => (root.dataset.theme === 'dark' ? 'dark' : 'light');

  function start(v) {
    if (v.dataset.started) return;
    v.dataset.started = '1';
    v.preload = 'auto';
    v.load();
  }

  // Clips with controls remember what the visitor did: 'auto' plays while on screen
  // (unless reduced motion is on), 'paused' / 'playing' follow the button.
  function wantsPlay(v) {
    if (!onScreen.has(v)) return false;
    const mode = v.dataset.mode || 'auto';
    return mode === 'playing' || (mode === 'auto' && !still.matches);
  }

  function sync(v) {
    const dark = effective() === 'dark';
    const src = dark ? v.dataset.srcDark : v.dataset.srcLight;
    const poster = dark ? v.dataset.posterDark : v.dataset.posterLight;
    const source = v.querySelector('source');
    if (v.getAttribute('poster') !== poster) v.setAttribute('poster', poster);
    v.muted = true;
    v.controls = still.matches && !v.clipControls;      // own controls replace the native ones
    const changed = source.getAttribute('src') !== src;
    if (changed) source.setAttribute('src', src);
    if (changed && v.dataset.started) {                  // swap the variant in place, keep the time
      const t = v.currentTime;
      v.addEventListener('loadedmetadata', () => { try { v.currentTime = t; } catch (e) { /* not seekable */ } }, { once: true });
      v.load();
    }
    if (wantsPlay(v)) {
      start(v);
      v.play().catch(() => {});
    } else {
      v.pause();
    }
  }

  function applyTheme() {
    const t = effective();
    root.dataset.themeEffective = t;
    if (toggle) toggle.setAttribute('aria-label', t === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
    clips.forEach(sync);
  }

  if (toggle) {
    toggle.addEventListener('click', () => {
      const next = effective() === 'dark' ? 'light' : 'dark';
      root.dataset.theme = next;
      try { localStorage.setItem('adele-theme', next); } catch (e) { /* private mode: not remembered */ }
      applyTheme();
    });
  }
  still.addEventListener('change', () => clips.forEach(sync));

  // ---------- play/pause button + time slider under a clip (video[data-controls]) ----------
  const ICONS = '<svg class="icon-pause" viewBox="0 0 16 16" aria-hidden="true"><path d="M5.5 3.5v9M10.5 3.5v9"/></svg>'
    + '<svg class="icon-play" viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3.2v9.6L12.8 8z"/></svg>';
  const clock = s => {
    s = Math.max(0, Math.floor(s || 0));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  };

  function addControls(v) {
    const bar = document.createElement('div');
    bar.className = 'clip-controls';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'clip-toggle';
    button.innerHTML = ICONS;
    const range = document.createElement('input');
    range.type = 'range';
    range.min = '0';
    range.max = '1000';
    range.step = '1';
    range.value = '0';
    range.className = 'clip-scrub';
    range.setAttribute('aria-label', 'Clip position');
    const time = document.createElement('span');
    time.className = 'clip-time';
    time.setAttribute('aria-hidden', 'true');
    bar.append(button, range, time);
    v.after(bar);
    v.clipControls = bar;

    let frame = 0;
    let dragging = false;
    let resume = false;         // the clip was playing when a pointer drag began
    let pendingSeek = null;     // slider position chosen before the clip had loaded

    function paint() {
      const d = v.duration;
      const f = d > 0 ? v.currentTime / d : 0;
      if (!dragging) range.value = String(Math.round(f * 1000));
      range.style.setProperty('--p', (dragging ? range.value / 10 : f * 100).toFixed(2) + '%');
      time.textContent = d > 0 ? `${clock(v.currentTime)} / ${clock(d)}` : '';
      range.setAttribute('aria-valuetext', d > 0 ? `${clock(v.currentTime)} of ${clock(d)}` : 'Clip not loaded yet');
    }
    function loop() {
      paint();
      frame = v.paused ? 0 : requestAnimationFrame(loop);
    }
    function state() {
      const playing = !v.paused;
      bar.dataset.state = playing ? 'playing' : 'paused';
      button.setAttribute('aria-label', playing ? 'Pause clip' : 'Play clip');
      if (playing && !frame) frame = requestAnimationFrame(loop);
      paint();
    }
    v.addEventListener('play', state);
    v.addEventListener('pause', state);
    v.addEventListener('timeupdate', () => { if (!frame) paint(); });
    v.addEventListener('loadedmetadata', () => {
      if (pendingSeek != null) { v.currentTime = pendingSeek * v.duration; pendingSeek = null; }
      paint();
    });
    state();

    function flip() {
      if (v.paused) {
        v.dataset.mode = 'playing';
        start(v);
        v.play().catch(() => {});
      } else {
        v.dataset.mode = 'paused';
        v.pause();
      }
    }
    button.addEventListener('click', flip);
    v.addEventListener('click', flip);

    range.addEventListener('input', () => {
      const f = range.value / 1000;
      if (!(v.duration > 0)) {
        pendingSeek = f;
        range.style.setProperty('--p', (f * 100).toFixed(2) + '%');
        start(v);
        return;
      }
      v.currentTime = f * v.duration;
      paint();
    });
    range.addEventListener('pointerdown', () => {
      dragging = true;
      resume = !v.paused;
      if (resume) v.pause();
    });
    const release = () => {
      dragging = false;
      if (resume) {
        resume = false;
        v.play().catch(() => {});
      }
      paint();
    };
    range.addEventListener('pointerup', release);
    range.addEventListener('pointercancel', release);
    range.addEventListener('change', release);
  }

  // ---------- clips: play muted while on screen ----------
  const seen = 'IntersectionObserver' in window
    ? new IntersectionObserver(entries => {
      for (const e of entries) {
        if (e.isIntersecting) onScreen.add(e.target); else onScreen.delete(e.target);
        sync(e.target);
      }
    }, { threshold: 0.25 })
    : null;

  function register(v) {
    if (v.hasAttribute('data-controls')) addControls(v);
    clips.push(v);
    if (seen) seen.observe(v); else onScreen.add(v);
    sync(v);
  }

  document.querySelectorAll('video[data-loop]:not([data-optional])').forEach(register);
  applyTheme();

  // Optional clips (the hybrid one): shown only if all four files exist, otherwise the
  // figure named in data-fallback stays.
  document.querySelectorAll('video[data-loop][data-optional]').forEach(v => {
    const figure = v.closest('figure');
    const fallback = document.getElementById(v.dataset.fallback);
    const urls = [v.dataset.srcLight, v.dataset.srcDark, v.dataset.posterLight, v.dataset.posterDark];
    const exists = url => fetch(url, { method: 'HEAD', cache: 'no-cache' }).then(r => r.ok, () => false);
    Promise.all(urls.map(exists)).then(found => {
      if (found.every(Boolean)) {
        if (fallback) fallback.remove();
        figure.hidden = false;
        register(v);
      } else {
        figure.remove();
        if (fallback) fallback.hidden = false;
        buildWeightsFigure();
      }
    });
  });
}
