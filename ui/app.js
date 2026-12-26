import { el, formula, inline, paragraphs, parseAnswer } from './render.js';
import { pushLevel, setBusy } from './wave.js';

const $ = (id) => document.getElementById(id);
const STATUS = {
  offline: 'Немає зв\'язку із сервером',
  loading: 'Завантажую моделі',
  listening: 'Слухаю',
  hearing: 'Чую мовлення',
  transcribing: 'Розпізнаю',
  generating: 'Генерую',
  paused: 'На паузі',
};
const LANGUAGES = { uk: 'Українська', ru: 'Російська', en: 'Англійська' };

let socket;
let state = { status: 'offline', listening: false, error: '' };
let settings = {};
let history = [];
let examples = [];
let currentId = null;
let renderQueued = false;
let pttSource = null;

const current = () => history.find((entry) => entry.id === currentId);
const questionInput = $('question');
const native = () => window.pywebview?.api;

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', `#i-${name}`);
  svg.append(use);
  return svg;
}

function send(message) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

function connect() {
  socket = new WebSocket(`ws://${location.host}/ws`);
  socket.onmessage = ({ data }) => handle(JSON.parse(data));
  socket.onclose = () => {
    setState({ status: 'offline', listening: false, error: '' });
    setTimeout(connect, 1000);
  };
}

function handle(message) {
  switch (message.type) {
    case 'snapshot':
      history = message.history;
      examples = message.examples;
      applySettings(message.settings);
      setState(message.state);
      if (!current()) currentId = history[0]?.id ?? null;
      showCurrent();
      break;
    case 'state': setState(message.state); break;
    case 'settings': applySettings(message.settings); break;
    case 'examples':
      examples = message.examples;
      if (!current()) renderAnswer();
      break;
    case 'level': pushLevel(message.value); break;
    case 'transcript': showTranscript(message); break;
    case 'answer': {
      const fresh = message.entry.id !== currentId;
      upsert(message.entry);
      currentId = message.entry.id;
      showCurrent(fresh);
      break;
    }
    case 'token': {
      const entry = history.find((item) => item.id === message.id);
      if (!entry) break;
      entry.text += message.text;
      if (entry.id === currentId) queueRender();
      break;
    }
    case 'done':
      upsert(message.entry);
      if (message.entry.id === currentId) renderAnswer();
      break;
    case 'devices': showDevices(message.devices); break;
    case 'reloaded':
      $('reload-result').textContent = `Карток: ${message.cards}, фрагментів: ${message.chunks}`;
      break;
  }
}

function upsert(entry) {
  const index = history.findIndex((item) => item.id === entry.id);
  if (index >= 0) history[index] = entry;
  else history = [entry, ...history].slice(0, 10);
}

// --- статус ---

function setState(next) {
  state = next;
  const label = state.listening ? 'Поставити на паузу' : 'Почати слухати';
  $('listen').title = label;
  $('listen').setAttribute('aria-label', label);
  $('listen').disabled = state.status === 'loading' || state.status === 'offline';
  $('listen').querySelector('use').setAttribute('href', state.listening ? '#i-pause' : '#i-play');
  $('status-text').textContent = STATUS[state.status];
  $('error').hidden = !state.error;
  $('error').replaceChildren(icon('warning'), el('span', { textContent: state.error }));
  setBusy(['loading', 'transcribing', 'generating'].includes(state.status));
}

$('listen').onclick = () => send({ type: 'listen', on: !state.listening });

// --- вопрос ---

function showTranscript({ text, final, question }) {
  const heard = $('heard');
  // Правку пользователя новой фразой не затираем
  const editing = document.activeElement === questionInput;
  if (final && question && !editing) {
    heard.hidden = true;
    return;
  }
  heard.hidden = false;
  heard.replaceChildren(text);
  if (final && !question) {
    const askHeard = el('button', { type: 'button', className: 'plain', textContent: 'Запитати це' });
    askHeard.onclick = () => { heard.hidden = true; ask(text); };
    const askCustom = el('button', { type: 'button', className: 'plain', textContent: 'Написати самому' });
    askCustom.onclick = () => { heard.hidden = true; writeQuestion(true); };
    heard.append(askHeard, askCustom);
  }
}

function ask(text) {
  if (text.trim()) send({ type: 'ask', text });
}

function updateAskButton() {
  const value = questionInput.value.trim();
  $('ask').hidden = !value || value === (current()?.question ?? '');
}

$('question-form').onsubmit = (event) => {
  event.preventDefault();
  ask(questionInput.value);
  questionInput.blur();
};
questionInput.oninput = updateAskButton;
questionInput.onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('question-form').requestSubmit();
  } else if (event.key === 'Escape') {
    questionInput.value = current()?.question ?? '';
    updateAskButton();
    questionInput.blur();
    event.stopPropagation();
  }
};

function writeQuestion(clear = false) {
  $('question-form').hidden = false;
  if (clear) {
    questionInput.value = '';
    updateAskButton();
  }
  questionInput.focus();
  if (!clear) questionInput.select();
}

// --- push-to-talk: удержание записывает, короткое нажатие отправляет текущую фразу ---

function press(source) {
  if (pttSource) return;
  pttSource = source;
  $('ptt').classList.add('active');
  send({ type: 'ptt', down: true });
}

function release(source) {
  if (!pttSource || (pttSource !== source && source !== 'any')) return;
  pttSource = null;
  $('ptt').classList.remove('active');
  send({ type: 'ptt', down: false });
}

const typing = () => $('settings').open || document.activeElement === questionInput;

addEventListener('keydown', (event) => {
  if (event.code === 'Space' && !typing()) {
    event.preventDefault();
    if (!event.repeat) press('space');
  } else if (event.metaKey && !event.shiftKey && !event.altKey) {
    const action = {
      Comma: openSettings,
      BracketLeft: () => step(1),
      BracketRight: () => step(-1),
      KeyL: writeQuestion,
    }[event.code];
    if (action) {
      event.preventDefault();
      action();
    }
  } else if (event.key === 'Escape' && !$('settings').open) {
    toggleHistory(false);
  }
});
addEventListener('keyup', (event) => {
  if (event.code !== 'Space' || pttSource !== 'space') return;
  event.preventDefault();
  release('space');
});
addEventListener('blur', () => release('any'));
$('ptt').onpointerdown = (event) => {
  event.preventDefault();
  $('ptt').setPointerCapture(event.pointerId);
  press('pointer');
};
$('ptt').onpointerup = $('ptt').onpointercancel = () => release('pointer');

// --- ответ ---

// Не чаще 12 раз в секунду: глазу хватает, а видеочип в это время нужен самой модели
function queueRender() {
  if (renderQueued) return;
  renderQueued = true;
  setTimeout(() => requestAnimationFrame(() => { renderQueued = false; renderAnswer(); }), 80);
}

// Формула и под ней имя каждой величины: «E — напруженість поля, В/м»
function formulas(items, symbols) {
  if (!items.length && !symbols.length) return [];
  const legend = symbols.map((line) => {
    const pair = line.match(/^((?:\$[^$]+\$[\s,;]*(?:і |та |и )?)+)\s*[—–:-]\s*(.+)$/);
    return pair
      ? el('li', {}, el('span', { className: 'symbol' }, inline(pair[1].trim())), el('span', {}, inline(pair[2])))
      : el('li', { className: 'whole' }, inline(line));
  });
  return [el(
    'div',
    { className: 'formulas' },
    ...items.map(formula),
    ...(legend.length ? [el('ul', { className: 'legend' }, ...legend)] : []),
  )];
}

function explanation({ say, formulas: tex, symbols, bullets, use }) {
  return [
    ...(say ? [el('p', { className: 'say' }, inline(say))] : []),
    ...formulas(tex, symbols),
    ...points(bullets),
    ...(use.length ? [section('Фізичний зміст і деталі', ...points(use))] : []),
  ];
}

function points(items) {
  const list = items.map((item) => el('li', {}, inline(item)));
  return items.length ? [el('ul', { className: 'points' }, ...list)] : [];
}

function section(title, ...children) {
  return el('section', { className: 'section' }, el('h2', { textContent: title }), ...children);
}

function questionRows(titles) {
  return el('div', { className: 'rows' }, ...titles.map((title) => {
    const button = el('button', { type: 'button' }, el('span', {}, inline(title)), icon('forward'));
    button.onclick = () => ask(title);
    return button;
  }));
}

// Длинную формулу лучше уменьшить, чем заставлять прокручивать; прокрутка остаётся на крайний случай
function fitFormulas() {
  for (const box of $('answer').querySelectorAll('.formula')) {
    box.style.fontSize = '';
    const ratio = box.clientWidth / box.scrollWidth;
    if (ratio < 1) box.style.fontSize = `${Math.max(15, Math.floor(24 * ratio * 10) / 10 - 0.2)}px`;
  }
}

function showCurrent(fresh = false) {
  const entry = current();
  if (document.activeElement !== questionInput) questionInput.value = entry?.question ?? '';
  updateAskButton();
  renderAnswer();
  if (fresh) {
    void $('answer').offsetWidth; // перезапускает анимацию появления
    $('answer').classList.add('fresh');
  }
  $('scroll').scrollTop = 0;
  renderHistory();
}

function renderEmpty() {
  const write = el('button', { type: 'button', className: 'plain', textContent: 'Написати питання' });
  write.onclick = () => writeQuestion(true);
  const nodes = [
    el('h1', { textContent: 'Запитай уголос' }),
    el('p', { textContent: 'Тут з\'явиться відповідь. Або введи 1–2 ключові слова вище й натисни Enter.' }),
    el('div', { className: 'more' }, write),
  ];
  if (examples.length) nodes.push(section('Є у твоїй базі', questionRows(examples)));
  $('answer').replaceChildren(el('div', { className: 'empty' }, ...nodes));
  $('latency').textContent = '';
}

const sameQuestion = (a, b) => {
  const plain = (text) => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
  return plain(a) === plain(b);
};

function renderAnswer() {
  // Каждый токен модели создаёт карточки заново: с этим классом анимация появления
  // начиналась бы с нуля на каждом токене, и формулы мигали бы до конца ответа
  $('answer').classList.remove('fresh');
  const entry = current();
  if (!entry) {
    renderEmpty();
    return;
  }

  const nodes = [];
  if (entry.notice) {
    nodes.push(el('p', { className: 'alert' }, icon('warning'), el('span', { textContent: entry.notice })));
  }
  if (entry.card) {
    // Карточка отвечает на свой вопрос, а он может отличаться от заданного: это должно быть видно
    if (!sameQuestion(entry.card.title, entry.question)) {
      nodes.push(el('p', { className: 'matched' }, inline(entry.card.title)));
    }
    nodes.push(...explanation(entry.card));
  }

  const llm = parseAnswer(entry.text, !entry.pending);
  const body = [
    ...explanation(llm),
    ...(llm.plain ? paragraphs(llm.plain) : []),
  ];
  if (entry.pending && !body.length) {
    body.push(el('p', { className: 'waiting' }, el('span', { className: 'spinner' }), 'Чекаю на відповідь моделі'));
  }
  if (!entry.grounded && entry.text) {
    nodes.push(el('p', { className: 'caution' }, 'Точної відповіді в конспекті немає. Модель відповідає з пам\'яті, перевір формули.'));
  }
  if (entry.grounded && entry.text && settings.llm_provider === 'ollama') {
    nodes.push(el('p', { className: 'caution' }, 'Локальна модель може помилятися у формулах, перевір.'));
  }
  if (body.length) nodes.push(...(entry.card ? [section('Доповнення моделі', ...body)] : body));

  const askModel = (textContent, className) => {
    const button = el('button', { type: 'button', className, textContent });
    button.onclick = () => send({ type: 'expand', id: entry.id });
    return el('div', { className: 'more' }, button);
  };
  const hasModel = settings.llm_provider !== 'none';
  const unknown = !entry.card && !entry.grounded && !entry.text && !entry.pending && !entry.notice;
  if (unknown) {
    nodes.push(el('p', { className: 'say' }, 'У базі цього немає.'));
    if (hasModel) nodes.push(askModel('Спитати модель', 'primary'));
  }

  if (entry.notes.length) {
    nodes.push(section('Із конспекту', ...entry.notes.map((note) => el(
      'div',
      { className: 'note' },
      el('h3', { textContent: note.heading.split(' › ').at(-1) }),
      ...paragraphs(note.text),
    ))));
  }

  const seen = new Set([entry.question.toLowerCase(), entry.card?.title.toLowerCase()]);
  const related = [...entry.related, ...llm.next].filter((title) => {
    const key = title.toLowerCase();
    return !seen.has(key) && seen.add(key);
  });
  if (related.length) {
    nodes.push(section(unknown ? 'Найближче в базі' : 'Пов\'язані теми', questionRows(related.slice(0, 5))));
  }

  if (!entry.pending && hasModel && (entry.card || entry.notes.length || entry.notice)) {
    const again = entry.text || entry.notice;
    nodes.push(askModel(again ? 'Запитати модель ще раз' : 'Доповнити відповіддю моделі', 'plain'));
  }
  $('answer').replaceChildren(...nodes);
  fitFormulas();
  renderLatency(entry.timing);
}

const seconds = (ms) => (ms < 1000 ? `${ms} мс` : `${(ms / 1000).toFixed(1).replace('.', ',')} с`);

function renderLatency({ stt, search, llm, total }) {
  const latency = $('latency');
  latency.textContent = total === undefined ? '' : `Відповідь за ${seconds(total)}`;
  latency.title = [
    total !== undefined && `До першого результату: ${total} мс`,
    stt != null && `Розпізнавання: ${stt} мс`,
    `Пошук: ${search} мс`,
    llm !== undefined && `Перший токен моделі: ${llm} мс`,
  ].filter(Boolean).join('\n');
}

// --- история и навигация ---

function renderHistory() {
  $('history-empty').hidden = history.length > 0;
  $('history').replaceChildren(...history.map((entry) => {
    const button = el('button', { type: 'button', textContent: entry.question, title: entry.question });
    if (entry.id === currentId) button.setAttribute('aria-current', 'true');
    button.onclick = () => {
      currentId = entry.id;
      showCurrent(true);
      if (innerWidth < 760) toggleHistory(false);
    };
    return el('li', {}, button);
  }));
  const index = history.findIndex((entry) => entry.id === currentId);
  const older = index >= 0 && index < history.length - 1;
  $('web-back').disabled = !older;
  $('web-forward').disabled = index <= 0;
  native()?.set_navigation(older, index > 0);
}

function step(offset) {
  const next = history[history.findIndex((entry) => entry.id === currentId) + offset];
  if (!next) return;
  currentId = next.id;
  showCurrent(true);
}

function toggleHistory(open = !document.body.classList.contains('show-history')) {
  document.body.classList.toggle('show-history', open);
  $('sidebar').inert = !open;
}

$('scroll').addEventListener('pointerdown', () => { if (innerWidth < 760) toggleHistory(false); });
$('web-history').onclick = () => toggleHistory();
$('web-back').onclick = () => step(1);
$('web-forward').onclick = () => step(-1);
$('web-settings').onclick = openSettings;

// --- настройки ---

const field = (name) => $('settings').querySelector(`[name="${name}"]`);

function applySettings(next) {
  settings = next;
  field('stt_language').replaceChildren(
    new Option('Автоматично', 'auto'),
    ...settings.stt_languages.map((code) => new Option(LANGUAGES[code] ?? code, code)),
  );
  for (const name of ['mic_boost', 'vad_pause', 'stt_language', 'answer_on', 'llm_mode', 'llm_provider']) {
    field(name).value = settings[name];
  }
  field('audio_device').value = settings.audio_device;
  showPause(settings.vad_pause);
}

function showPause(value) {
  $('pause-value').textContent = `${Number(value).toFixed(1).replace('.', ',')} с`;
}

function showDevices(devices) {
  const select = field('audio_device');
  select.replaceChildren(
    new Option('Стандартний мікрофон', ''),
    ...devices.map(({ name, system }) => new Option(system ? `${name} (звук системи)` : name, name)),
  );
  if (settings.audio_device && !devices.some(({ name }) => name === settings.audio_device)) {
    select.append(new Option(`${settings.audio_device} (не підключено)`, settings.audio_device));
  }
  select.value = settings.audio_device;
  $('system-hint').hidden = devices.some(({ system }) => system);
}

function openSettings() {
  if ($('settings').open) return;
  $('reload-result').textContent = '';
  send({ type: 'devices' });
  $('settings').showModal();
}

$('reload').onclick = () => {
  $('reload-result').textContent = 'Завантажую';
  send({ type: 'reload' });
};
field('vad_pause').oninput = ({ target }) => showPause(target.value);
$('settings').addEventListener('change', ({ target }) => {
  let value = target.value;
  if (target.name === 'vad_pause') value = Number(value);
  if (target.name === 'mic_boost') value = value === 'true';
  send({ type: 'settings', changes: { [target.name]: value } });
});

// --- окно приложения ---

window.companion = { step, toggleHistory: () => toggleHistory(), openSettings };

// Окно двигается за любое пустое место и за нижнюю панель; текст остаётся выделяемым
const CONTROLS = 'button, a, input, select, textarea, label, output';
let dragFrom = null;

function overText(x, y) {
  const node = document.caretRangeFromPoint(x, y)?.startContainer;
  if (node?.nodeType !== Node.TEXT_NODE) return false;
  const range = document.createRange();
  range.selectNodeContents(node);
  return [...range.getClientRects()].some((box) =>
    x >= box.left - 4 && x <= box.right + 4 && y >= box.top - 2 && y <= box.bottom + 2);
}

function onScrollbar(target, x) {
  const box = target.closest('main, .sidebar, dialog');
  return box && box.scrollHeight > box.clientHeight && x > box.getBoundingClientRect().right - 12;
}

addEventListener('mousedown', (event) => {
  const { target, clientX: x, clientY: y } = event;
  dragFrom = null;
  if (event.button || !native()?.drag || target.closest(CONTROLS) || onScrollbar(target, x)) return;
  if (!target.closest('.dock') && overText(x, y)) return;
  // Иначе вместе с окном потянется выделение. Снятие фокуса возвращаем вручную
  event.preventDefault();
  document.activeElement?.blur();
  getSelection().removeAllRanges();
  dragFrom = { x, y };
});
addEventListener('mousemove', ({ buttons, clientX, clientY }) => {
  if (!dragFrom) return;
  if (!(buttons & 1)) dragFrom = null;
  else if (Math.hypot(clientX - dragFrom.x, clientY - dragFrom.y) > 3) {
    native().drag(dragFrom.x, dragFrom.y);
    dragFrom = null;
  }
});
addEventListener('mouseup', () => { dragFrom = null; });

async function syncNative() {
  document.documentElement.style.setProperty('--accent', await native().accent());
  setBusy(false);
  setState(state);
  renderHistory();
}
if (native()?.accent) syncNative();
else addEventListener('pywebviewready', syncNative);
addEventListener('focus', () => native()?.accent && syncNative());
addEventListener('resize', fitFormulas);

connect();
