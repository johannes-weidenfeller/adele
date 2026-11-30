# ADELE project page

Source for <https://johannes-weidenfeller.github.io/adele/> (GitHub Pages, branch `gh-pages`).
Plain HTML, CSS and JavaScript, no build step. Layout follows the Jojo4D project page.

## Files

- `index.html`, `style.css`
- `method.js` hoverable overview figure (stage boxes, wires and inspector text; coordinates in units of the figure scaled to 1200 wide)
- `components.js` tab switchers, theme toggle, the looping clips and their play/pause + time slider (`video[data-controls]`),
  the optional hybrid clip with the schedule figure as fallback (`static/js/weights-fig.js` builds its SVG)
- `offset.js` the depth-offset sampling figure (paper Fig. 10 left) drawn as SVG, with the width slider and sample count
- `video.js` the video slot: set `VIDEO_ID` (first line) to the YouTube ID, empty shows the placeholder
- `results.js` ours-vs-baseline divider slider, data in `static/results/data.js`. Images load only near the section,
  the view thumbnail stands in (blurred) until the pair is in, and the other views plus the next scene are fetched when idle
- `tables.js` quantitative tables transcribed from the paper, 1st/2nd/3rd place colors as in the paper
- `tools/render_results.py` renders every scene (GPU, nvdiffrast) into `static/results/<scene>/<view>/` and writes `data.js` (`--merge`)
- `tools/scores.json` per-scene scores shown under the slider (paper Tables 1 to 3)

## Media and themes

The page has a light and a dark theme. Light is the default for everyone (the OS setting is ignored),
dark only when chosen with the header toggle, which is saved in `localStorage` (`adele-theme`). Colors are tokens on `:root`
in `style.css`, redefined for dark. White figures (paper figures, method diagram, schedule plot)
sit on a white card in the dark theme. Result renders and failure images stay on white in both.

- `static/videos/teaser{,-light}.mp4` (+ `teaser-poster{,-light}.webp`): the qualitative part of the
  SIGGRAPH Asia Fast Forward, re-rendered without the wordmark on black and on white, with input
  images of each object on the left. `static/images/social.jpg` is the link preview.
- `static/components/adaptive-grid{,-light}.mp4` (+ posters): the Lego optimization with the adaptive
  grid, on black and on white.
- `static/components/hybrid{,-light}.mp4` (+ `hybrid-poster{,-light}.webp`): the hybrid-training clip. The page shows
  it only if all four files answer a HEAD request, otherwise the loss-weight schedule figure.
- Clips list both variants in `data-src-light/-dark` and `data-poster-light/-dark`; `components.js`
  picks one per theme, loads it when it scrolls into view and plays it muted. Clips with `data-controls`
  get a play/pause button and a time slider and remember a pause. With reduced motion the poster stays
  until play is pressed (the teaser gets the native controls).
- `static/components/offset-alignment.webp`: paper Fig. 4 as a row, cut from the arXiv PDF's embedded image.
  `offset-ray.webp` (paper Fig. 10 left) is only the no-JavaScript fallback of the SVG figure in `offset.js`.
- `static/failures/`: crops of the result renders in `static/results/` with the artifact ringed.
- Build scripts: `/local/home/weidenfj/reconstruction/adele_site_media/` (`render/`, `scripts/`).

## Adding a baseline to the result sliders

1. Add an entry to `METHODS` in `tools/render_results.py` (display name and a function that
   returns the mesh path and frame per scene). Vertex colors are used when the PLY has them.
2. Optionally add its per-scene scores to `tools/scores.json` (missing values show as n/a).
3. Render and merge (instantnsr env, so the shared nvdiffrast build cache is reused):

       E=/home/weidenfj/miniconda3/envs/instantnsr
       env -u CUDA_HOME PATH=$E/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=<gpu> $E/bin/python tools/render_results.py --scenes dtu-24 ...
       python tools/render_results.py --merge

The page lists, per view, every method whose images exist.
