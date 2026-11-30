// Quantitative tables transcribed from the paper (Tables 1 to 4). Lower is better unless noted.
{
  const T = {
    dtu: {
      columns: ['24', '37', '40', '55', '63', '65', '69', '83', '97', '105', '106', '110', '114', '118', '122', 'Mean'],
      lowerBetter: true,
      groups: [
        ['Implicit', [
          ['NeRF', '1.90 1.60 1.85 0.58 2.28 1.27 1.47 1.67 2.05 1.07 0.88 2.53 1.06 1.15 0.96 1.49'],
          ['VolSDF', '1.14 1.26 0.81 0.49 1.25 0.70 0.72 1.29 1.18 0.70 0.66 1.08 0.42 0.61 0.55 0.86'],
          ['NeuS', '1.00 1.37 0.93 0.43 1.10 0.65 0.57 1.48 1.09 0.83 0.52 1.20 0.35 0.49 0.54 0.84'],
          ['Neuralangelo', '0.37 0.72 0.35 0.35 0.87 0.54 0.53 1.29 0.97 0.73 0.47 0.74 0.32 0.41 0.43 0.61'],
        ]],
        ['Gaussian', [
          ['3DGS', '2.14 1.53 2.08 1.68 3.49 2.21 1.43 2.07 2.22 1.75 1.79 2.55 1.53 1.52 1.50 1.96'],
          ['SuGaR', '1.47 1.33 1.13 0.61 2.25 1.71 1.15 1.63 1.62 1.07 0.79 2.45 0.98 0.88 0.79 1.33'],
          ['GaussianSurfels', '0.66 0.93 0.54 0.41 1.06 1.14 0.85 1.29 1.53 0.79 0.82 1.58 0.45 0.66 0.53 0.88'],
          ['2DGS', '0.48 0.91 0.39 0.39 1.01 0.83 0.81 1.36 1.27 0.76 0.70 1.40 0.40 0.76 0.52 0.80'],
          ['GOF', '0.50 0.82 0.37 0.37 1.12 0.74 0.73 1.18 1.29 0.68 0.77 0.90 0.42 0.66 0.49 0.74'],
          ['RaDe-GS', '0.46 0.73 0.33 0.38 0.79 0.75 0.76 1.19 1.22 0.62 0.70 0.78 0.36 0.68 0.47 0.68'],
          ['PGSR', '0.34 0.58 0.29 0.29 0.78 0.58 0.54 1.01 0.73 0.51 0.49 0.69 0.31 0.37 0.38 0.53'],
        ]],
        ['Mesh', [
          ['Triangle Splatting', '0.98 1.07 1.07 0.51 1.67 1.44 1.17 1.32 1.75 0.98 0.96 1.11 0.56 0.93 0.72 1.06'],
          ['MeshSplatting', '0.77 0.72 0.74 0.60 0.89 1.00 0.81 1.09 1.19 0.58 0.68 0.93 0.63 0.66 0.59 0.79'],
          ['MILo', '0.43 0.74 0.34 0.37 0.80 0.74 0.70 1.21 1.22 0.66 0.62 0.80 0.37 0.76 0.48 0.68'],
          ['Mesh Splatting', '0.46 0.73 0.49 0.43 0.77 0.82 0.65 1.03 0.95 0.52 0.58 0.59 0.37 0.44 0.42 0.62'],
          ['IMLS-Splatting', '0.52 1.02 0.37 0.32 0.86 0.50 0.48 1.15 0.76 0.59 0.37 0.67 0.33 0.33 0.34 0.57'],
          ['ADELE (ours)', '0.41 0.54 0.28 0.32 0.93 0.58 0.50 1.16 0.71 0.58 0.37 0.59 0.33 0.32 0.33 0.53', true],
        ]],
      ],
      note: 'Chamfer distance in mm on 15 DTU scans (lower is better).',
    },
    bmvs: {
      columns: ['Basketball', 'Bear', 'Bread', 'Camera', 'Clock', 'Cow', 'Dog', 'Doll', 'Dragon', 'Durian', 'Fountain', 'Gundam', 'House', 'Jade', 'Man', 'Monster', 'Sculpture', 'Stone', 'Mean'],
      lowerBetter: true,
      groups: [
        ['Implicit', [
          ['NeuS', '2.96 3.00 2.85 2.61 2.75 2.04 2.75 2.17 2.95 3.14 3.03 1.62 3.23 4.25 2.29 1.92 2.10 2.51 2.68'],
        ]],
        ['Gaussian', [
          ['Surfels', '1.59 1.52 1.41 1.75 5.08 3.21 2.97 2.32 2.93 4.01 2.65 0.97 1.76 3.49 2.23 1.36 3.07 2.02 2.46'],
          ['SuGaR', '8.00 9.73 7.65 7.77 9.21 8.69 9.27 8.75 9.76 8.04 9.05 7.32 7.28 10.7 9.29 8.20 8.98 9.19 8.71'],
          ['PGSR', '0.92 1.05 0.74 1.51 1.64 1.09 1.35 1.33 1.51 1.63 1.50 0.92 1.18 3.01 1.17 0.97 1.25 1.08 1.35'],
        ]],
        ['Mesh', [
          ['IMLS-Splatting', '2.48 1.86 2.69 3.61 2.96 2.80 2.85 2.32 2.39 3.35 2.83 1.78 3.01 5.10 2.61 1.99 2.04 2.85 2.75'],
          ['Mesh Splatting', '1.26 1.16 0.75 1.75 1.99 1.30 2.08 2.02 1.57 2.36 2.37 0.90 1.94 3.27 1.52 1.30 1.64 1.64 1.71'],
          ['MILo', '0.83 0.95 1.46 1.01 2.03 1.38 2.23 1.42 1.36 1.35 2.47 0.79 1.45 3.02 2.90 1.13 2.31 1.09 1.62'],
          ['ADELE (ours)', '0.91 1.14 0.95 1.19 2.60 1.23 1.73 1.44 1.38 2.19 1.71 0.68 1.70 2.85 1.35 0.92 1.27 1.28 1.47', true],
        ]],
      ],
      note: 'Chamfer distance on 18 BlendedMVS scenes (lower is better). MILo and PGSR were trained with the same auxiliary mask loss as ours.',
    },
    nerf: {
      columns: ['Chair', 'Drums', 'Ficus', 'Hotdog', 'Lego', 'Mats.', 'Mic', 'Ship', 'Avg'],
      lowerBetter: false,
      groups: [
        ['PSNR ↑', [
          ['PGSR', '27.12 16.40 22.13 29.60 27.41 14.86 24.95 24.69 23.40'],
          ['MILo', '24.28 21.74 24.39 28.56 24.98 22.00 24.80 24.67 24.43'],
          ['ADELE (ours)', '28.61 23.14 27.05 30.64 29.70 22.20 26.91 23.49 26.47', true],
        ]],
        ['SSIM ↑', [
          ['PGSR', '0.939 0.848 0.899 0.958 0.921 0.723 0.929 0.812 0.879'],
          ['MILo', '0.915 0.874 0.901 0.947 0.891 0.858 0.898 0.795 0.885'],
          ['ADELE (ours)', '0.958 0.916 0.946 0.964 0.953 0.865 0.948 0.801 0.919', true],
        ]],
      ],
      note: 'We report PSNR and SSIM for renderings of the extracted meshes with their per-vertex diffuse albedo. These values measure the meshes themselves and not the native renderer of each method, such as Gaussian splatting or volume rendering.',
    },
    ablation: {
      columns: ['DTU', 'BlendedMVS'],
      lowerBetter: true,
      groups: [
        ['Configuration', [
          ['Full model (ours)', '0.53 1.47', true],
          ['Without mesh-based rendering', '0.79 3.17'],
          ['Without hybrid training', '0.72 1.98'],
          ['Without densification', '0.59 5.37'],
          ['Without offset sampling', '0.55 1.56'],
        ]],
      ],
      note: 'Mean Chamfer distance of ablated variants (lower is better). Offset sampling changes the averages little but removes convex artifacts in the affected scenes.',
    },
  };

  function render(key) {
    const spec = T[key];
    const host = document.getElementById('table-' + key);
    const table = document.createElement('table');
    table.className = 'results-table';
    const head = table.createTHead().insertRow();
    head.append(Object.assign(document.createElement('th'), { textContent: 'Method', scope: 'col' }));
    spec.columns.forEach((c, i) => {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = c;
      if (i === spec.columns.length - 1 && /Mean|Avg/.test(c)) th.className = 'mean';
      head.append(th);
    });
    const body = table.createTBody();
    for (const [group, rows] of spec.groups) {
      if (spec.groups.length > 1 || key !== 'ablation') {
        const gr = body.insertRow();
        gr.className = 'group-row';
        const th = document.createElement('th');
        th.colSpan = spec.columns.length + 1;
        th.textContent = group;
        gr.append(th);
      }
      const values = rows.map(r => r[1].split(' ').map(Number));
      // best per column within the block (blocks of the NeRF table are separate protocols)
      const scope = key === 'nerf' ? values : null;
      rows.forEach(([name, , ours], r) => {
        const tr = body.insertRow();
        if (ours) tr.className = 'is-ours';
        tr.append(Object.assign(document.createElement('th'), { textContent: name, scope: 'row' }));
        values[r].forEach((v, c) => {
          const td = tr.insertCell();
          td.textContent = rows[r][1].split(' ')[c];
          if (c === spec.columns.length - 1 && /Mean|Avg/.test(spec.columns[c])) td.classList.add('mean');
          const pool = scope || spec.groups.flatMap(([, rs]) => rs.map(x => x[1].split(' ').map(Number)));
          // 1st / 2nd / 3rd place per column over distinct values (ties share a place), as in the paper
          const ranked = [...new Set(pool.map(x => x[c]))].sort((a, b) => spec.lowerBetter ? a - b : b - a);
          const place = ranked.indexOf(v);
          if (place >= 0 && place < 3) td.classList.add('rank-' + (place + 1));
        });
      });
    }
    const scroll = document.createElement('div');
    scroll.className = 'table-scroll';
    scroll.append(table);
    const note = document.createElement('p');
    note.className = 'table-note';
    note.textContent = spec.note;
    const legend = document.createElement('p');
    legend.className = 'table-legend';
    legend.innerHTML = 'Cell colors mark the <span class="rank-1">1st</span>, <span class="rank-2">2nd</span> and <span class="rank-3">3rd</span> place in each column'
      + (key === 'nerf' ? ', ranked separately for PSNR and SSIM.' : '.');
    host.append(scroll, legend, note);
    if (key === 'ablation') {
      const fig = document.createElement('figure');
      fig.className = 'ablation-figure';
      fig.innerHTML = '<a href="static/images/ablations.webp"><img src="static/images/ablations.webp" width="2400" height="878" loading="lazy" decoding="async"'
        + ' alt="Normal maps of four scenes. Top row: full ADELE. Bottom row: without mesh-based optimization, without hybrid training, without densification and without mesh offset rendering."></a>'
        + '<div class="ablation-labels" aria-hidden="true"><span>No mesh-based optimization</span><span>No hybrid training</span><span>No densification</span><span>No mesh offset rendering</span></div>'
        + '<figcaption>Top row: full model. Bottom row: the variant named below each column, on DTU and BlendedMVS scenes.</figcaption>';
      host.append(fig);
    }
  }
  Object.keys(T).forEach(render);
}
