// Превращает текст с LaTeX и лёгким Markdown в DOM. Текст приходит от LLM и из файлов,
// поэтому HTML нигде не вставляется строкой: только textContent и вывод KaTeX.

const INLINE = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\$([^$\n]+?)\$|\\\(([\s\S]+?)\\\)|\*\*(.+?)\*\*|`([^`]+)`/g;

export function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const KATEX_MACROS = {
  '\\rot': '\\operatorname{rot}',
  '\\div': '\\operatorname{div}',
  '\\grad': '\\operatorname{grad}',
  '\\vv': '\\boldsymbol{#1}',
  '\\dd': '\\mathrm{d}',
  '\\pd': '\\frac{\\partial #1}{\\partial #2}',
};

// Пока модель пишет, ответ пересобирается много раз: готовые формулы копируем, а не считаем заново
const rendered = new Map();

function math(tex, displayMode) {
  const key = `${displayMode}${tex}`;
  let node = rendered.get(key);
  if (!node) {
    node = el('span');
    katex.render(tex, node, { displayMode, throwOnError: false, trust: false, macros: KATEX_MACROS });
    if (rendered.size >= 600) rendered.delete(rendered.keys().next().value);
    rendered.set(key, node);
  }
  return node.cloneNode(true);
}

export function formula(tex) {
  return el('div', { className: 'formula' }, math(tex, true));
}

export function inline(text) {
  const out = document.createDocumentFragment();
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    out.append(text.slice(last, m.index));
    const display = m[1] ?? m[2];
    const tex = m[3] ?? m[4];
    if (display !== undefined) out.append(math(display, true));
    else if (tex !== undefined) {
      // Иначе точка или запятая после формулы может уехать на новую строку
      const [tail] = text.slice(m.index + m[0].length).match(/^[.,;:!?)»]*/);
      out.append(tail ? el('span', { className: 'glued' }, math(tex, false), tail) : math(tex, false));
      last = m.index + m[0].length + tail.length;
      continue;
    }
    else if (m[5] !== undefined) out.append(el('strong', {}, inline(m[5])));
    else out.append(el('code', { textContent: m[6] }));
    last = m.index + m[0].length;
  }
  out.append(text.slice(last));
  return out;
}

export function paragraphs(text) {
  return text.split(/\n\s*\n/).map((part) => el('p', {}, inline(part)));
}

const stripBullet = (line) => line.replace(/^\s*(?:[-*•]|\d+[.)])\s+/, '').trim();

// Формат задаёт OUTPUT_FORMAT в companion/llm_client.py. Текст может быть недописан:
// незакрытые формулы и начатый маркер показываем, только когда они дойдут целиком.
export function parseAnswer(text, complete) {
  const parts = { SAY: '', FORMULAS: '', SYMBOLS: '', USE: '', NEXT: '' };
  const source = complete ? text : text.replace(/\[\[?[A-Z]*\]?$/, '');
  const pieces = source.split(/\[\[(SAY|FORMULAS|SYMBOLS|USE|NEXT)\]\]/);
  for (let i = 1; i < pieces.length; i += 2) parts[pieces[i]] += pieces[i + 1];

  const lines = (part) => {
    const list = part.split('\n').map(stripBullet).filter(Boolean);
    const open = list.length && list.at(-1).split('$').length % 2 === 0;
    if (complete || !open) return list;
    return [...list.slice(0, -1), list.at(-1).replace(/\$[^$]*$/, '')].filter(Boolean);
  };
  let found = [...parts.FORMULAS.matchAll(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g)];
  // Локальные модели часто берут формулу в одинарные доллары: иначе она молча пропадала
  if (!found.length) found = [...parts.FORMULAS.matchAll(/\$([^$\n]+?)\$/g)];
  // Одинокий символ — не формула: локальная модель так перечисляет обозначения
  const formulas = found.map((m) => (m[1] ?? m[2]).trim())
    .filter((tex) => !/^\\?[A-Za-z]+(_\{?\w+\}?)?$/.test(tex));
  // Маленькие модели перечисляют темы одной строкой через запятую
  const topics = lines(parts.NEXT);
  const next = topics.length === 1 ? topics[0].split(/[,;]\s+/) : topics;
  return {
    say: lines(parts.SAY).join(' '),
    formulas,
    symbols: lines(parts.SYMBOLS),
    bullets: [],
    use: lines(parts.USE),
    next: complete ? next.map((topic) => topic.replace(/\.$/, '')) : [],
    // Небольшие локальные модели иногда игнорируют формат: тогда показываем текст как есть
    plain: pieces.length === 1 ? source.trim() : '',
  };
}
