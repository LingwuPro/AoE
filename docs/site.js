'use strict';
const $ = id => document.getElementById(id);
const labels = [...document.querySelectorAll('[data-zh]')].map(node => [node, node.innerHTML]);
let zh = new URLSearchParams(location.search).get('lang') === 'zh';
let bench = 0, view = 0, clip = 0;
const t = (en, cn) => zh ? cn : en;

// Paper Tables 1–4. Columns are LIBERO, LIBERO-Plus, RoboTwin Easy and Hard.
const rows = [
  ['Action replay', '直接回放动作', 72.3, 76.2, 66.7, 70.0],
  ['Recorded + AoE', '真实帧 + AoE', 57.0, 47.0, 65.3, 60.7],
  ['WAN2.2', 'WAN2.2', 0.3, 0.5, 1.9, 1.3],
  ['WAN2.2 + VITA', 'WAN2.2 + VITA', 47.0, 29.9, 59.6, 40.4],
  ['Cosmos', 'Cosmos', 0.4, 0.4, 1.6, 1.1],
  ['Cosmos + VITA', 'Cosmos + VITA', 51.7, 30.3, 57.7, 36.4],
];
const scopes = [
  ['Mean over four held-out task suites.', '四个留出任务套件的平均值。'],
  ['Overall success after training on LIBERO. Replay excludes robot initialization.', '在 LIBERO 上训练后跨环境测试。回放不含机器人初始状态扰动项。'],
  ['Two folds of 25 tasks each, evaluated on Easy.', '每折 25 个任务，双折交叉验证，Easy 设置。'],
  ['Two folds of 25 tasks each, evaluated on Hard.', '每折 25 个任务，双折交叉验证，Hard 设置。'],
];

function mark(id, idx) {
  [...$(id).children].forEach((node, i) => node.setAttribute('aria-pressed', String(idx === i)));
}
function select(id, change) {
  $(id).addEventListener('click', event => {
    const btn = event.target.closest('button');
    if (btn) change([...$(id).children].indexOf(btn));
  });
}

function drawBench(index) {
  bench = index;
  mark('benchmark', bench);
  const bars = $('bars');
  if (!bars.children.length) {
    bars.innerHTML = rows.map(() => '<div class="row"><span></span><div class="track" aria-hidden="true"><i></i></div><b></b></div>').join('');
  }
  rows.forEach((row, i) => {
    const el = bars.children[i], value = row[bench+2];
    el.firstChild.textContent = t(row[0],row[1]);
    el.style.setProperty('--p', value + '%');
    el.lastChild.textContent = value.toFixed(1) + '%';
  });
  $('scope').textContent = t(...scopes[index]) + t(' AoE recovers actions from all video sources. Generated videos use one sample per reset.', ' 所有视频均由 AoE 恢复动作，每个初始状态只生成一条视频。');
}
function drawMap(index) {
  view = index;
  mark('dataset', view);
  const name = $('dataset').children[view].textContent;
  const file = ['libero','robotwin','droid','agibot'][view];
  $('mapLink').href = $('map').src = 'media/' + file + '.jpg';
  $('map').alt = t('Attention maps for ', '注意力图 · ') + name;
  $('view').textContent = name + (index < 2 ? t(' · Unseen tasks.',' · 未见任务。') : t(' · Validation examples.',' · 验证集样例。'));
}

const clips = [
  ['pour', '0:54', 'Pouring water', '倒水', 'The wrist tilts the bottle over the cup, then brings it back upright.', '手腕在杯口上方倾斜瓶身，随后将瓶子扶正。'],
  ['basket', '1:08', 'Filling a basket', '桌面整理 · 收纳', 'Watch how the grasp changes between the handled cup and the pieces of fruit.', '观察夹爪在拿取带柄杯子和不同水果时，如何调整抓取姿态。'],
  ['upright', '1:17', 'Standing bottles up', '桌面整理 · 扶正', 'The robot stands the fallen bottles upright one by one.', '机器人逐个扶正倒在桌上的瓶子。'],
  ['sort', '0:55', 'Sorting bottles', '瓶子分类', 'The robot moves standing bottles into a new arrangement on the table.', '机器人移动直立的瓶子，改变它们在桌面上的排列。'],
  ['tissue', '0:23', 'Pulling a tissue', '抽取纸巾', 'The gripper lifts a tissue. This attempt received partial credit and was marked incomplete.', '夹爪提起纸巾。这次尝试获得了部分分数，记录为未完成。']
];
const video = $('viewer');
function drawClips() {
  $('clips').innerHTML = clips.map(([file, duration, en, cn], i) =>
    '<button type="button"><img loading="lazy" src="media/'+file+'.jpg" alt=""><span>'+t(en,cn)+
    '<small>'+duration+'　'+(i === 4 ? t('Incomplete','未完成') : t('Success','成功'))+'</small></span></button>'
  ).join('');
  setCaption();
}
function setCaption() {
  mark('clips',clip);
  const [, ,en,cn,desc,descCN] = clips[clip];
  video.setAttribute('aria-label', t(en,cn));
  $('caption').textContent = t(desc, descCN);
}
function chooseClip(index) {
  if (index !== clip) {
    clip = index;
    const file = 'media/' + clips[index][0];
    video.pause();
    video.poster = file + '.jpg';
    video.src = file + '.mp4';
    setCaption();
  }
  video.play().catch(() => { /* The native play control remains available. */ });
}
function localize() {
  document.documentElement.lang = zh ? 'zh-CN' : 'en';
  labels.forEach(([node, en]) => {
    if (zh) node.textContent = node.dataset.zh;
    else node.innerHTML = en;
  });
  $('lang').textContent = t('中文','EN');
  $('lang').lang = zh ? 'en' : 'zh-CN';
  const headings = document.querySelectorAll('thead th');
  document.querySelectorAll('tbody tr').forEach(row => [...row.querySelectorAll('td')].forEach((td,i) => {
    td.dataset.title = headings[i+1].textContent;
  }));
  drawBench(bench);
  drawMap(view);
  drawClips();
}
$('lang').onclick = () => {
  zh = !zh;
  localize();
  const u = new URL(location.href);
  if (zh) u.searchParams.set('lang','zh');
  else u.searchParams.delete('lang');
  if (location.protocol !== 'file:') history.replaceState(null,'',u);
};
select('benchmark', drawBench);
select('dataset', drawMap);
select('clips', chooseClip);
let copied;
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('bib').textContent);
    $('copy').textContent = t('Copied ✓','已复制 ✓');
  } catch {
    const range = document.createRange();
    range.selectNodeContents($('bib'));
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    $('copy').textContent = t('Selected · Ctrl/Cmd+C','已选中 · Ctrl/Cmd+C');
  }
  clearTimeout(copied);
  copied = setTimeout(() => { $('copy').textContent = t('Copy BibTeX','复制 BibTeX'); }, 2400);
};
localize();
