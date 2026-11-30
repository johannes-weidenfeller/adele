# ADELE project page

Source for <https://johannes-weidenfeller.github.io/adele/> (GitHub Pages, branch `gh-pages`).
Plain HTML, CSS and JavaScript, no build step. Layout follows the Jojo4D project page.

## Files

- `index.html`, `style.css`
- `method.js` hoverable overview figure (stage boxes, wires and inspector text; coordinates in units of the figure scaled to 1200 wide)
- `components.js` tab switchers, the hybrid-training figure and the looping clips (`static/js/weights-fig.js` builds its SVG)
- `video.js` the video slot: set `VIDEO_ID` (first line) to the YouTube ID, empty shows the placeholder
- `results.js` ours-vs-baseline divider slider, data in `static/results/data.js`
- `tables.js` quantitative tables transcribed from the paper, 1st/2nd/3rd place colors as in the paper
- `tools/render_results.py` renders every scene (GPU, nvdiffrast) into `static/results/<scene>/<view>/` and writes `data.js` (`--merge`)
- `tools/scores.json` per-scene scores shown under the slider (paper Tables 1 to 3)

## Media

- `static/videos/teaser.mp4` (+ `teaser-poster.webp`, `static/images/social.jpg` for link previews): the qualitative part of the
  SIGGRAPH Asia Fast Forward (re-rendered without the wordmark) with input images of each object on the left.
- `static/components/adaptive-grid.mp4` (+ poster): the Lego optimization from the Fast Forward (`part1_optimization.mp4`).
- `static/components/offset-rendering.webp`: paper Fig. 10 (left) above Fig. 4, cut from the arXiv PDF's embedded images.
- `static/failures/`: crops of the result renders in `static/results/` with the artifact ringed.
- Clips marked `data-loop` play muted while on screen (`components.js`); with reduced motion they show the poster and controls.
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
