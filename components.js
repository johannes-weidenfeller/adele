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

  // Looping clips (teaser, adaptive grid): muted autoplay while on screen.
  // With reduced motion they stay on the poster frame and get controls instead.
  const clips = [...document.querySelectorAll('video[data-loop]')];
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  function settle() {
    for (const v of clips) {
      v.muted = true;
      v.controls = still.matches;
      if (still.matches) v.pause();
    }
  }
  settle();
  still.addEventListener('change', settle);
  if ('IntersectionObserver' in window) {
    const seen = new IntersectionObserver(entries => {
      for (const e of entries) {
        if (still.matches) continue;
        if (e.isIntersecting) e.target.play().catch(() => {});
        else e.target.pause();
      }
    }, { threshold: 0.25 });
    clips.forEach(v => seen.observe(v));
  } else if (!still.matches) {
    clips.forEach(v => v.play().catch(() => {}));
  }
}
