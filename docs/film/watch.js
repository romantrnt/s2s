'use strict';
const byId = id => document.getElementById(id);
const movie = byId('movie'), language = byId('language'), cc = byId('cc'), sound = byId('sound');
const flags = [...language.querySelectorAll('.flag')];
const releases = 'https://github.com/romantrnt/s2s/releases/download/first-sample-v3/';
const films = [
  {
    code: 'en', name: 'English', title: 'First Sample', file: 'S2S_EN_v3.mp4',
    switchTo: 'English. Switch to Russian', unmute: 'Sound on', captions: 'Subtitles', save: 'Download MP4',
    note: 'Synthetic voices. For noncommercial viewing only.',
    error: 'This browser could not load the film. Try the MP4 link.'
  },
  {
    code: 'ru', name: 'Русский', title: 'Первый сэмпл · elevenlabs.io', file: 'S2S_RU_v3-elevenlabs.io.mp4',
    switchTo: 'Русский. Переключить на китайский', unmute: 'Включить звук', captions: 'Субтитры', save: 'Скачать MP4',
    note: 'Голос диктора синтезирован в ElevenLabs. Только для некоммерческого просмотра.',
    error: 'Видео не загрузилось. Можно скачать MP4 по ссылке выше.'
  },
  {
    code: 'zh', name: '简体中文', title: '第一个采样点', file: 'S2S_ZH_v3.mp4',
    switchTo: '简体中文，普通话配音。切换到英语', unmute: '开启声音', captions: '字幕', save: '下载 MP4',
    note: '普通话合成配音。仅限非商业观看。',
    error: '视频无法加载，请使用上方的 MP4 下载链接。'
  }
];
let active = -1, currentTrack, captions = true, pending = null, generation = 0;
function captionUI() {
  cc.setAttribute('aria-pressed', String(captions));
}
function subtitleMode() {
  if (currentTrack) currentTrack.track.mode = captions ? 'showing' : 'disabled';
  captionUI();
}
function volumeUI() {
  sound.hidden = !movie.muted && movie.volume > 0;
}
function moveFlag(index) {
  const before = flags[active], after = flags[index];
  flags.forEach(f => {
    f.getAnimations().forEach(a => a.cancel());
    f.classList.toggle('active', f === after);
  });
  if (!before || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  before.animate([
    {visibility: 'visible', transform: 'translateY(0) rotateX(0)', opacity: 1},
    {visibility: 'visible', transform: 'translateY(-8px) rotateX(87deg) scale(.9)', opacity: 0}
  ], {duration: 175, easing: 'cubic-bezier(.4,0,.9,.5)'});
  after.animate([
    {transform: 'translateY(9px) rotateX(-85deg) scale(.72)', opacity: 0},
    {transform: 'translateY(-2px) rotateX(9deg) scale(1.08)', opacity: 1, offset: .65},
    {transform: 'translateY(0) rotateX(0deg) scale(1)', opacity: 1}
  ], {delay: 72, duration: 420, easing: 'cubic-bezier(.17,.74,.29,1)', fill: 'backwards'});
}
async function play(id) {
  try { await movie.play() }
  catch (err) {
    // A new origin may need a second click before it can play audio.
    if (id !== generation || err.name !== 'NotAllowedError' || movie.muted) return;
    movie.muted = true;
    volumeUI();
    try { await movie.play() } catch { /* The native play control stays available. */ }
  }
}
function select(index) {
  const f = films[index], id = ++generation;
  const start = pending ?? (movie.ended ? 0 : movie.currentTime);
  const resume = active === -1 || !movie.paused;
  const rate = movie.playbackRate;
  pending = start;
  moveFlag(index);
  active = index;
  const url = new URL(location.href);
  url.searchParams.set('lang', f.code);
  history.replaceState(null, '', url);
  document.documentElement.lang = f.code === 'zh' ? 'zh-Hans' : f.code;
  document.title = 'S2S · ' + f.title;
  byId('title').textContent = f.title;
  byId('note').textContent = f.note;
  byId('error').hidden = true;
  language.title = f.switchTo;
  language.setAttribute('aria-label', f.switchTo);
  sound.querySelector('span').textContent = f.unmute;
  cc.querySelector('span').textContent = f.captions;
  cc.title = f.captions;
  cc.setAttribute('aria-label', f.captions);
  byId('download').textContent = f.save;
  byId('download').href = releases + f.file;
  // A single decoder keeps the page from fetching the other two full films.
  movie.pause();
  movie.poster = 'first-sample-' + f.code + '.jpg';
  movie.lang = document.documentElement.lang;
  currentTrack?.remove();
  const track = document.createElement('track');
  currentTrack = track;
  track.kind = 'subtitles';
  track.label = f.name;
  track.srclang = movie.lang;
  track.src = 'first-sample-' + f.code + '.vtt';
  track.default = captions;
  movie.append(track);
  movie.src = f.file;
  movie.onloadedmetadata = () => {
    if (id !== generation) return;
    movie.playbackRate = rate;
    if (start > 0) movie.currentTime = Math.min(start, movie.duration);
    pending = null;
    subtitleMode();
  };
  movie.load();
  subtitleMode();
  volumeUI();
  if (resume) play(id);
}
function next() { select((active + 1) % films.length) }
language.onclick = next;
movie.onerror = () => {
  byId('error').textContent = films[active].error;
  byId('error').hidden = false;
};
movie.onvolumechange = volumeUI;
movie.textTracks.onchange = () => {
  if (pending !== null || !currentTrack) return;
  captions = currentTrack.track.mode === 'showing';
  captionUI();
};
sound.onclick = () => {
  if (!movie.volume) movie.volume = 1;
  movie.muted = false;
  volumeUI();
  if (movie.paused) play(generation);
};
cc.onclick = () => { captions = !captions; subtitleMode() };
document.addEventListener('keydown', event => {
  if (event.altKey || event.metaKey || event.ctrlKey || event.repeat) return;
  if (event.code === 'KeyL') next();
  else if (event.code === 'KeyC') cc.click();
  else if (event.code === 'KeyF') {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (movie.requestFullscreen) movie.requestFullscreen().catch(() => {});
    else movie.webkitEnterFullscreen?.();
  } else if (event.code === 'Space' && event.target === document.body) {
    if (movie.paused) play(generation); else movie.pause();
  } else return;
  event.preventDefault();
}, true);
const wanted = new URLSearchParams(location.search).get('lang');
select(Math.max(0, films.findIndex(f => f.code === wanted)));
