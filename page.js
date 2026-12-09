// LightHarmony3D project page: BibTeX copy, figure lightbox, and the draggable comparison viewer.
(function () {
  'use strict';

  // ---- BibTeX copy -------------------------------------------------------------------------------------------
  var copy = document.getElementById('copy-bib');
  if (copy) copy.addEventListener('click', function () {
    var text = document.getElementById('bib').textContent;
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(function () {
      copy.textContent = 'Copied'; setTimeout(function () { copy.textContent = 'Copy'; }, 1600);
    }).catch(function () {
      var r = document.createRange(); r.selectNodeContents(document.getElementById('bib'));
      var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
    });
  });

  // ---- Lightbox: open the whole figure fitted to the window; click to zoom into detail, drag to pan -------------
  var box = document.getElementById('lightbox'), view = document.getElementById('lightbox-view'), big = document.getElementById('lightbox-img');
  var zoomed = false, drag = null, moved = false, nat = { w: 1, h: 1 };
  function size(w) { big.style.width = Math.floor(w) + 'px'; big.style.height = Math.floor(w * nat.h / nat.w) + 'px'; }
  function room() {                      // the space the figure may take, measured with no scrollbars showing
    size(0);
    var cs = getComputedStyle(view);
    return { w: view.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight),
             h: view.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom) };
  }
  function fitWidth(r) { return nat.w * Math.min(r.w / nat.w, r.h / nat.h, 1.5); }   // whole figure in view, both directions
  function setZoom(on, cx, cy) {
    var r = room(), fw = fitWidth(r);
    zoomed = on; big.classList.toggle('zoomed', on);
    if (on) {
      var w = Math.max(nat.w, fw * 2), h = w * nat.h / nat.w;
      size(w);
      view.scrollLeft = (cx == null ? 0.5 : cx) * w - view.clientWidth / 2;
      view.scrollTop = (cy == null ? 0.5 : cy) * h - view.clientHeight / 2;
    } else { size(fw); view.scrollLeft = 0; view.scrollTop = 0; }
  }
  function openBox(img) {
    nat.w = +img.getAttribute('width') || img.naturalWidth || 1; nat.h = +img.getAttribute('height') || img.naturalHeight || 1;
    big.src = img.currentSrc || img.src; big.alt = img.alt; box.hidden = false; document.body.classList.add('locked'); setZoom(false);
    document.getElementById('lightbox-close').focus();
  }
  function closeBox() { box.hidden = true; document.body.classList.remove('locked'); big.removeAttribute('src'); }
  window.addEventListener('resize', function () { if (!box.hidden && !zoomed) setZoom(false); });
  Array.prototype.forEach.call(document.querySelectorAll('.plate img'), function (img) {
    img.tabIndex = 0; img.setAttribute('role', 'button');
    img.addEventListener('click', function () { openBox(img); });
    img.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openBox(img); } });
  });
  document.getElementById('lightbox-close').addEventListener('click', closeBox);
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && !box.hidden) closeBox(); });
  view.addEventListener('pointerdown', function (e) {
    var vr = view.getBoundingClientRect();
    if (e.clientX - vr.left >= view.clientWidth || e.clientY - vr.top >= view.clientHeight) return;   // on a scrollbar
    if (e.target !== big) { closeBox(); return; }
    drag = { x: e.clientX, y: e.clientY, l: view.scrollLeft, t: view.scrollTop }; moved = false;
    if (e.pointerType === 'mouse') { view.setPointerCapture(e.pointerId); e.preventDefault(); }
  });
  view.addEventListener('pointermove', function (e) {
    if (!drag || e.pointerType !== 'mouse') return;
    var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) moved = true;
    if (zoomed) { view.scrollLeft = drag.l - dx; view.scrollTop = drag.t - dy; }
  });
  view.addEventListener('pointercancel', function () { drag = null; });
  view.addEventListener('pointerup', function (e) {
    if (!drag) return;
    var wasMoved = moved || Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y) > 4; drag = null;
    if (wasMoved) return;              // a drag, not a click (drag is only set when the press started on the figure;
    var r = big.getBoundingClientRect();   // with the pointer captured, e.target here is the view, not the figure)
    setZoom(!zoomed, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  });

  // ---- Comparison viewer ---------------------------------------------------------------------------------------
  // Each clip is a 3 x 2 sheet of synchronized tiles: 0 ours, 1 ground truth, 2 MV-CoLight, 3 GI-GS, 4 GaSLight, 5 ComGS (Trace).
  // The clips hold each test view for a third of a second; the speed button plays them at half or double that pace.
  var stage = document.getElementById('cmp-stage');
  if (!stage) return;
  var canvas = document.getElementById('cmp-canvas'), ctx = canvas.getContext('2d');
  var divider = document.getElementById('cmp-divider'), leftTag = document.getElementById('cmp-left'), playBtn = document.getElementById('cmp-play');
  var speedBtn = document.getElementById('cmp-speed'), SPEEDS = [0.5, 1, 2], speed = 1;
  var COLS = 3, TW = 720, TH = 404, OURS = 0;
  var split = 0.5, method = 1, video = null, poster = new Image(), raf = 0, userPaused = false;

  function tile(i) { return { x: (i % COLS) * TW, y: Math.floor(i / COLS) * TH }; }
  function draw() {
    var src = (video && video.readyState >= 2) ? video : (poster.complete && poster.naturalWidth ? poster : null);
    if (!src) return;
    var W = canvas.width, H = canvas.height, sx = Math.round(split * TW), a = tile(method), b = tile(OURS);
    if (sx > 0) ctx.drawImage(src, a.x, a.y, sx, TH, 0, 0, split * W, H);
    if (sx < TW) ctx.drawImage(src, b.x + sx, b.y, TW - sx, TH, split * W, 0, W - split * W, H);
  }
  function loop() { draw(); raf = requestAnimationFrame(loop); }
  function setSplit(v) {
    split = Math.min(1, Math.max(0, v));
    divider.style.left = (split * 100) + '%'; divider.setAttribute('aria-valuenow', Math.round(split * 100));
    leftTag.style.opacity = split < 0.12 ? 0 : 1;
    draw();
  }
  function loadCase(name) {
    if (video) { video.pause(); video.removeAttribute('src'); video.load(); }
    poster = new Image(); poster.onload = draw; poster.src = 'assets/compare/syncom_' + name + '.jpg';
    video = document.createElement('video');
    video.muted = true; video.loop = true; video.playsInline = true; video.preload = 'auto';
    video.src = 'assets/compare/syncom_' + name + '_3fps.mp4';
    setSpeed(speed);
    if (!userPaused) { var p = video.play(); if (p && p.catch) p.catch(function () {}); }
  }
  function setSpeed(v) {
    speed = v;
    if (video) { video.defaultPlaybackRate = v; video.playbackRate = v; }
    speedBtn.textContent = v + '\u00d7'; speedBtn.setAttribute('aria-label', 'Playback speed ' + v + '\u00d7, press to change');
  }
  function press(group, btn) {
    Array.prototype.forEach.call(group, function (b) { b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'); });
  }
  var caseBtns = document.querySelectorAll('[data-case]'), methodBtns = document.querySelectorAll('[data-method]');
  Array.prototype.forEach.call(caseBtns, function (b) {
    b.addEventListener('click', function () { press(caseBtns, b); loadCase(b.getAttribute('data-case')); });
  });
  Array.prototype.forEach.call(methodBtns, function (b) {
    b.addEventListener('click', function () { press(methodBtns, b); method = +b.getAttribute('data-method'); leftTag.textContent = b.textContent; draw(); });
  });
  playBtn.addEventListener('click', function () {
    userPaused = !userPaused;
    if (userPaused) video.pause(); else video.play();
    playBtn.textContent = userPaused ? '▶' : '❚❚'; playBtn.setAttribute('aria-label', userPaused ? 'Play' : 'Pause');
  });

  speedBtn.addEventListener('click', function () { setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]); });

  var dragging = false;
  function fromEvent(e) { var r = stage.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width); }
  stage.addEventListener('pointerdown', function (e) {
    if (e.target === playBtn || e.target === speedBtn) return;
    dragging = true; stage.setPointerCapture(e.pointerId); fromEvent(e); e.preventDefault();
  });
  stage.addEventListener('pointermove', function (e) { if (dragging) fromEvent(e); });
  stage.addEventListener('pointerup', function () { dragging = false; });
  stage.addEventListener('pointercancel', function () { dragging = false; });
  divider.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowLeft') { setSplit(split - 0.02); e.preventDefault(); }
    if (e.key === 'ArrowRight') { setSplit(split + 0.02); e.preventDefault(); }
  });

  // only decode while the viewer is on screen
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) {
      var on = es[0].isIntersecting;
      cancelAnimationFrame(raf);
      if (on) { if (!userPaused && video) { var p = video.play(); if (p && p.catch) p.catch(function () {}); } loop(); }
      else if (video) video.pause();
    }, { threshold: 0.05 }).observe(stage);
  } else { loop(); }

  setSplit(0.5); loadCase('artwall_horse');
})();
