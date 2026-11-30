// Hoverable method diagram, adapted from the Jojo4D project page.
// Coordinates are in units of the overview figure (paper Fig. 2) scaled to 1200 wide.
{
  const diagram = document.querySelector('.method-diagram');
  const art = diagram.querySelector('img');
  const width = 1200;
  const height = 406.66;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  const stages = [
    {
      id: 'grid', title: 'Adaptive tetrahedral grid', box: [8, 40, 145, 186],
      description: 'The scene geometry lives on a tetrahedral grid whose vertex positions are optimized. New vertices are inserted where positional gradients are large, and vertices that do not contribute to any training view are pruned.',
    },
    {
      id: 'delaunay', title: 'Delaunay re-triangulation', box: [118, 2, 164, 36],
      description: 'The grid connectivity is periodically rebuilt with Delaunay triangulation. This keeps the tetrahedra valid while vertices move, are inserted or are removed.',
    },
    {
      id: 'sdf', title: 'SDF hash grid', box: [150, 280, 115, 127],
      description: 'A multi-resolution hash grid predicts a signed distance value at every grid vertex. The vertex positions go in and the SDF samples come back.',
    },
    {
      id: 'mesh', title: 'Mesh extraction', box: [285, 28, 135, 154],
      description: 'Marching Tetrahedra (DMTet) places a mesh vertex on every grid edge where the SDF changes sign. The result is a watertight triangle mesh.',
    },
    {
      id: 'raster', title: 'Rasterization', box: [505, 40, 160, 130],
      description: 'NVDiffrast rasterizes the mesh into anti-aliased depth and normal maps for every training view.',
    },
    {
      id: 'offset', title: 'Mesh offset sampling', box: [503, 214, 158, 142],
      description: 'Around the rasterized depth of each pixel, several 3D points are drawn by inverse sampling a sigmoid opacity profile along the ray. A learnable parameter sets how far the samples spread around the surface.',
    },
    {
      id: 'app', title: 'Appearance hash grid', box: [715, 210, 155, 135],
      description: 'A second hash grid encodes an appearance feature at every sample point.',
    },
    {
      id: 'mlp', title: 'Color MLP', box: [870, 45, 110, 135],
      description: 'A shallow network predicts a color for each depth-offset sample from its appearance feature, the encoded viewing direction and the surface normal. These sample colors are blended with the opacity weights from offset sampling into the pixel color.',
    },
    {
      id: 'loss', title: 'Photometric supervision', box: [1030, 55, 170, 262],
      description: 'The rendered image is compared with the input image through an L1 loss. A mask loss and mesh regularizers are added when masks are available.',
    },
    {
      id: 'vol', title: 'Volumetric branch', box: [995, 320, 205, 87],
      description: 'Early in training, NeuS-style volumetric rendering of the same SDF hash grid adds a second image loss that stabilizes the coarse geometry. Its weight is phased out as training continues.',
    },
  ];

  const connections = [
    ['grid', 'mesh', 'M155 95H288'],
    ['grid', 'sdf', 'M195 95V268'],
    ['sdf', 'mesh', 'M215 268V95H288'],
    ['grid', 'delaunay', 'M150 72C162 70 170 60 173 46'],
    ['delaunay', 'grid', 'M144 23C127 26 119 38 120 54'],
    ['mesh', 'raster', 'M420 95H500'],
    ['raster', 'offset', 'M583 170V218'],
    ['raster', 'mlp', 'M668 104H858'],
    ['offset', 'app', 'M657 263H715'],
    ['app', 'mlp', 'M791 210V144H858'],
    ['mlp', 'loss', 'M980 104H1057'],
    ['sdf', 'vol', 'M262 370H1063'],
    ['app', 'vol', 'M791 345V370H1063'],
    ['mlp', 'vol', 'M910 212V370H1063'],
  ];

  function svg(tag, attributes = {}) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  }

  const overlay = svg('svg', { class: 'method-signals', viewBox: `0 0 ${width} ${height}`, 'aria-hidden': 'true' });
  // The space between panels (with the original arrows) stays on the back layer.
  // Each stage paints its own slice of the same decoded artwork on top.
  const backdrop = svg('clipPath', { id: 'method-connectors-clip', clipPathUnits: 'objectBoundingBox' });
  const holes = stages.map(({ box: [x, y, w, h] }) => {
    // Overlap at the seams so fractional CSS pixels stay opaque at any zoom.
    const inset = Math.min(8, w / 4, h / 4);
    return `M${(x + inset) / width} ${(y + inset) / height}h${(w - 2 * inset) / width}v${(h - 2 * inset) / height}h-${(w - 2 * inset) / width}Z`;
  });
  backdrop.append(svg('path', { d: 'M0 0H1V1H0Z ' + holes.join(' '), 'clip-rule': 'evenodd' }));
  const defs = svg('defs');
  defs.append(backdrop);
  const wires = svg('g');
  overlay.append(defs, wires);
  diagram.append(overlay);

  const note = document.createElement('aside');
  note.className = 'method-inspector';
  note.hidden = true;
  note.setAttribute('aria-hidden', 'true'); // The same explanation is available on the stage button.
  const title = document.createElement('strong');
  const description = document.createElement('span');
  note.append(title, description);
  diagram.append(note);

  let active = null;
  let input = null;

  function positionNote() {
    if (!active) return;
    const bounds = diagram.getBoundingClientRect();
    const [x, y, w, h] = active.box;
    const above = bounds.top;
    const below = window.innerHeight - bounds.bottom;
    const left = (x + w / 2) / width * bounds.width - note.offsetWidth / 2;
    note.style.left = Math.max(0, Math.min(bounds.width - note.offsetWidth, left)) + 'px';
    const room = note.offsetHeight + 10;
    const preferAbove = y + h / 2 < height / 2;
    note.classList.toggle('is-above', above >= room ? preferAbove || below < room : below < room && above > below);
  }

  function clear() {
    if (!active) return;
    active.button.setAttribute('aria-pressed', 'false');
    active.piece.classList.remove('is-active');
    diagram.classList.remove('is-exploring');
    note.hidden = true;
    wires.replaceChildren();
    active = null;
    input = null;
  }

  function activate(stage, interaction) {
    if (active === stage) {
      input = interaction;
      return;
    }
    clear();
    active = stage;
    input = interaction;
    diagram.classList.add('is-exploring');
    stage.button.setAttribute('aria-pressed', 'true');
    stage.piece.classList.add('is-active');
    for (const [from, to, d] of connections) {
      if (from !== stage.id && to !== stage.id) continue;
      wires.append(svg('path', { d, class: 'method-wire' }));
      wires.append(svg('path', { d, class: 'method-flow', pathLength: 100 }));
    }
    title.textContent = stage.title;
    description.textContent = stage.description;
    note.dataset.stage = stage.id;
    note.hidden = false;
    positionNote();
  }

  for (const stage of stages) {
    const button = document.createElement('button');
    button.className = 'method-stage';
    button.type = 'button';
    button.setAttribute('aria-label', stage.title);
    button.setAttribute('aria-description', stage.description);
    button.setAttribute('aria-pressed', 'false');
    const [x, y, w, h] = stage.box;
    const piece = art.cloneNode(false);
    piece.className = 'method-piece';
    piece.alt = '';
    piece.removeAttribute('loading');
    piece.setAttribute('aria-hidden', 'true');
    piece.style.clipPath = `inset(${100 * y / height}% ${100 * (width - x - w) / width}% ${100 * (height - y - h) / height}% ${100 * x / width}%)`;
    piece.style.transformOrigin = `${100 * (x + w / 2) / width}% ${100 * (y + h / 2) / height}%`;
    Object.assign(button.style, {
      left: x / width * 100 + '%', top: y / height * 100 + '%',
      width: w / width * 100 + '%', height: h / height * 100 + '%',
    });
    stage.button = button;
    stage.piece = piece;
    diagram.append(piece, button);

    button.addEventListener('pointerenter', event => {
      if (event.pointerType === 'mouse') activate(stage, 'mouse');
    });
    button.addEventListener('pointerleave', () => {
      if (active === stage && input === 'mouse') clear();
    });
    button.addEventListener('focus', () => {
      if (button.matches(':focus-visible')) activate(stage, 'keyboard');
    });
    button.addEventListener('blur', () => {
      if (active === stage && input === 'keyboard') clear();
    });
    button.addEventListener('pointerup', event => {
      if (event.pointerType !== 'touch' && event.pointerType !== 'pen') return;
      if (active === stage && input === 'touch') clear();
      else activate(stage, 'touch');
    });
    button.addEventListener('click', event => {
      if (event.detail === 0) activate(stage, 'keyboard');
    });
  }

  document.addEventListener('pointerdown', event => {
    if (active && !event.target.closest('.method-stage')) clear();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') clear();
  });
  window.addEventListener('resize', positionNote);
  if ('ResizeObserver' in window) new ResizeObserver(positionNote).observe(note);
  window.addEventListener('scroll', positionNote, { passive: true });
  reducedMotion.addEventListener('change', clear);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) clear();
    }).observe(diagram);
  }
}
