// Живая волна голоса. Столбики — настоящие уровни звука с сервера, а не декоративная анимация.

const BAR = 3;
const STEP = 5;
const canvas = document.getElementById('wave');
const context = canvas.getContext('2d');
const still = matchMedia('(prefers-reduced-motion: reduce)');
let levels = [];
let busy = false;
let frame = 0;

function draw(time) {
  frame = 0;
  const { clientWidth: width, clientHeight: height } = canvas;
  const scale = devicePixelRatio;
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
  }
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.clearRect(0, 0, width, height);
  context.fillStyle = getComputedStyle(canvas).color;
  const count = Math.floor(width / STEP);
  for (let i = 0; i < count; i += 1) {
    const level = levels[levels.length - count + i] ?? 0;
    // Пока идёт распознавание или ответ, по замершей волне проходит гребень
    const crest = busy && !still.matches ? Math.max(0, Math.sin(time / 170 - i * 0.22)) ** 3 * 0.5 : 0;
    const size = Math.max(BAR, Math.min(1, level + crest) * height);
    context.globalAlpha = level + crest > 0.06 ? 0.45 + 0.55 * (i / count) : 0.25;
    context.beginPath();
    context.roundRect(i * STEP, (height - size) / 2, BAR, size, BAR / 2);
    context.fill();
  }
  if (busy && !still.matches) schedule();
}

function schedule() {
  frame ||= requestAnimationFrame(draw);
}

export function pushLevel(value) {
  levels.push(Math.sqrt(value));
  if (levels.length > 400) levels = levels.slice(-200);
  schedule();
}

export function setBusy(value) {
  busy = value;
  schedule();
}

new ResizeObserver(schedule).observe(canvas);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', schedule);
