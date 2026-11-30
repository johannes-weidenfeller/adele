// Set the YouTube video ID here (e.g. 'Ysh19mboTIU') once the video is uploaded.
// While it is empty the page shows the 'Video coming soon' placeholder.
const VIDEO_ID = 'xZ2UMFvLDXs';

if (VIDEO_ID) {
  const slot = document.getElementById('video-slot');
  const frame = document.createElement('iframe');
  frame.width = 1280;
  frame.height = 720;
  frame.loading = 'lazy';
  frame.src = 'https://www.youtube-nocookie.com/embed/' + VIDEO_ID;
  frame.title = slot.dataset.title;
  frame.referrerPolicy = 'strict-origin-when-cross-origin';
  frame.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
  frame.allowFullscreen = true;
  slot.replaceChildren(frame);
}
