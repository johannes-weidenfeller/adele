// Tab switchers (key components, quantitative tables), the hybrid-training figure and the looping clips.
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
  const holder = document.querySelector('#weights-figure');
  if (holder && window.WFig) {
    const panel = (row, i, w, h) => ({ href: `static/components/${row}-stage${i}.webp`, w, h });
    const imgs = {
      vol: [1, 2, 3, 4].map(i => panel('vol', i, 420, 370)),
      mesh: [1, 2, 3, 4].map(i => panel('mesh', i, 420, 386)),
    };
    const settings = JSON.parse(JSON.stringify(window.WFig.DEFAULTS));
    settings.bg = 'none';
    const { svg } = window.WFig.buildSVG(settings, imgs);
    holder.innerHTML = svg;
    const node = holder.querySelector('svg');
    node.removeAttribute('width');
    node.removeAttribute('height');
    node.setAttribute('role', 'img');
    node.setAttribute('aria-label', 'Renderings of a Lego scene early, midway and late in training for volumetric and mesh-based rendering, above a plot in which the volumetric loss weight falls to zero while the mesh weight rises to one between iterations 1000 and 3000.');
    node.querySelectorAll('[style]').forEach(el => el.removeAttribute('style'));
  }

  // Theme: follows the OS unless the header toggle chose one (saved in localStorage).
  // Clips carry a light (white backdrop) and a dark (black backdrop) variant.
  const root = document.documentElement;
  const osDark = window.matchMedia('(prefers-color-scheme: dark)');
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  const toggle = document.getElementById('theme-toggle');
  const clips = [...document.querySelectorAll('video[data-loop]')];
  const onScreen = new Set();
  const effective = () => root.dataset.theme || (osDark.matches ? 'dark' : 'light');

  function sync(v) {
    const dark = effective() === 'dark';
    const src = dark ? v.dataset.srcDark : v.dataset.srcLight;
    const poster = dark ? v.dataset.posterDark : v.dataset.posterLight;
    const source = v.querySelector('source');
    if (v.getAttribute('poster') !== poster) v.setAttribute('poster', poster);
    v.muted = true;
    v.controls = still.matches;
    const changed = source.getAttribute('src') !== src;
    if (changed) source.setAttribute('src', src);
    const wantPlay = onScreen.has(v) && !still.matches;
    if (changed && v.dataset.started) v.load();          // swap the variant in place
    if (wantPlay) {
      if (!v.dataset.started) { v.dataset.started = '1'; v.preload = 'auto'; v.load(); }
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
  osDark.addEventListener('change', () => { if (!root.dataset.theme) applyTheme(); });
  still.addEventListener('change', () => clips.forEach(sync));

  // Looping clips play muted while on screen; with reduced motion they keep the
  // poster frame and get controls instead.
  if ('IntersectionObserver' in window) {
    const seen = new IntersectionObserver(entries => {
      for (const e of entries) {
        if (e.isIntersecting) onScreen.add(e.target); else onScreen.delete(e.target);
        sync(e.target);
      }
    }, { threshold: 0.25 });
    clips.forEach(v => seen.observe(v));
  } else {
    clips.forEach(v => onScreen.add(v));
  }
  applyTheme();
}
