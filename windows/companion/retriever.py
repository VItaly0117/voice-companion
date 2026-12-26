"""Гибридный поиск по карточкам и конспекту: BM25 + эмбеддинги.

Проверка порога на своей базе: uv run python -m companion.retriever "вопрос" ["вопрос" ...]
"""

import hashlib
import json
import logging
import math
import re
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from companion.config import STATE_DIR, Settings, load_settings
from companion.models import MODELS_DIR

log = logging.getLogger(__name__)

STOPWORDS = frozenset(
    "а але без більш бо був бути в вам вас весь від він вона вони все всі ви да дай для до його "
    "є ж за з зі и из или им их і й к как какая какие какой ко когда кто ли між мене мне может "
    "можна можно мы на над не него нет ні но ну о об один он она они от по под поясни при про с "
    "со та так такий така таке такое такой такая там те ти то тоді того той только ты у уже хто "
    "це цей ця чем чему чи чим что чтобы ще що щоб это этот эта я як яка яке який які якого "
    "объясни расскажи розкажи розкажіть сформулируй сформулюй сформулюйте скажи скажіть "
    "назови назви назвіть опиши опишіть доведи доведіть виведи виведіть наведи наведіть дайте "
    "пожалуйста будь ласка чего чому почему равна равен равно дорівнює называется називається "
    "запиши запишите запишіть поясните поясніть формула формулу формулируется формулюється "
    "смысл зміст отличаются отличается відрізняються відрізняється означает означає найти знайти "
    "посчитать порахувати навіщо потрібен потрібна потрібне потрібно потрібні зачем нужен нужна "
    "нужно нужны работает працює відбувається происходит суть".split()
)
_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
_INLINE_MATH = re.compile(r"\$[^$]*\$|\\\([^)]*\\\)")
HEADING_MARGIN = 0.1
# Замер на 160 перефразировках: у карточек смысл важнее слов, а слова считаются только по вопросу
# и ключевым фразам. Совпадения в тексте ответа тянули чужие карточки
CARD_MEANING = 0.6
# Замер на базе электродинамики: оффтоп даёт 0.16–0.25, длинные перефразы по конспекту — от 0.50
GROUNDED = 0.45
# Другие названия темы: ищем по ним, но ни модели, ни в окне не показываем
_ALIASES = re.compile(r"^(?:Російською|Українською|Ключові слова|Ключевые слова):\s*(.+)$", re.M)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def tokenize(text: str) -> list[str]:
    """Обрезка до 5 букв заменяет стеммер: готового украинского нет, а терминам этого хватает."""
    words = re.findall(r"\w+", text.lower().replace("ё", "е"))
    return [w[:5] for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


class Bm25:
    def __init__(self, documents: list[list[str]], k1: float = 1.4, b: float = 0.6):
        self._docs = [Counter(doc) for doc in documents]
        lengths = np.array([len(doc) or 1 for doc in documents], dtype=float)
        self._norm = k1 * (1 - b + b * lengths / (lengths.mean() if len(lengths) else 1))
        self._k1 = k1
        frequency = Counter(token for doc in self._docs for token in doc)
        n = len(documents)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}
        # Незнакомое слово может быть и мусором, и ключевым термином, поэтому вес средний
        self._unknown_idf = float(np.median(list(self._idf.values()))) if self._idf else 1.0

    def scores(self, query: list[str]) -> np.ndarray:
        result = np.zeros(len(self._docs))
        for token in set(query):
            idf = self._idf.get(token, 0.0)
            if idf:
                tf = np.array([doc[token] for doc in self._docs])
                result += idf * tf * (self._k1 + 1) / (tf + self._norm)
        return result

    def coverage(self, query: list[str]) -> np.ndarray:
        """Доля веса запроса, найденная в документе. В отличие от BM25 лежит в [0, 1]."""
        weights = {t: self._idf.get(t, self._unknown_idf) for t in set(query)}
        total = sum(weights.values())
        if not total:
            return np.zeros(len(self._docs))
        return np.array(
            [sum(w for t, w in weights.items() if t in doc) / total for doc in self._docs]
        )


@dataclass
class Card:
    title: str
    say: str
    keywords: list[str] = field(default_factory=list)
    formulas: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    use: list[str] = field(default_factory=list)
    related: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, raw: dict) -> "Card":
        title = raw.get("question") or raw.get("title")
        answer = raw.get("answer") or raw.get("summary")
        if not title or not answer:
            raise ValueError(f"потрібні question/title і answer/summary: {str(raw)[:80]}")
        keywords = raw.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.split(",") if k.strip()]
        lines = [line.strip() for line in _MATH.sub("", answer).splitlines() if line.strip()]
        listed = [_BULLET.sub("", line) for line in lines if _BULLET.match(line)]
        return cls(
            title=title,
            say=" ".join(line for line in lines if not _BULLET.match(line)),
            keywords=keywords,
            formulas=raw.get("formulas") or [(a or b).strip() for a, b in _MATH.findall(answer)],
            symbols=raw.get("symbols") or [],
            bullets=raw.get("bullets") or listed,
            use=raw.get("use") or [],
            related=raw.get("related") or [],
        )

    def view(self) -> dict:
        names = ("title", "say", "formulas", "symbols", "bullets", "use")
        return {name: getattr(self, name) for name in names}


@dataclass
class Chunk:
    heading: str
    text: str
    aliases: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.heading.split(" › ")[-1]


def split_markdown(text: str, limit: int = 1500) -> list[Chunk]:
    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        body.clear()
        aliases = [a.strip(" .") for line in _ALIASES.findall(content) for a in line.split(",")]
        content = _ALIASES.sub("", content).strip()
        if not content:
            return
        part, title = "", " › ".join(name for _, name in path)
        # Делим по абзацам, чтобы не разрезать блок $$...$$
        for paragraph in re.split(r"\n\s*\n", content):
            if part and len(part) + len(paragraph) > limit:
                chunks.append(Chunk(title, part, aliases))
                part = ""
            part = f"{part}\n\n{paragraph}" if part else paragraph
        chunks.append(Chunk(title, part, aliases))

    in_code = False
    for line in text.splitlines():
        in_code ^= line.lstrip().startswith("```")
        heading = None if in_code else re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line)
        if heading:
            flush()
            level = len(heading[1])
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, heading[2]))
        else:
            body.append(line)
    flush()
    return chunks


class Embedder:
    """Эмбеддинги с кэшем на диске: повторный старт не пересчитывает базу."""

    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model, cache_dir=str(MODELS_DIR))
        name = hashlib.sha1(model.encode()).hexdigest()[:10]
        self._path = STATE_DIR / f"embeddings-{name}.npz"
        self._cache: dict[str, np.ndarray] = {}
        if self._path.exists():
            try:
                with np.load(self._path) as data:
                    self._cache = dict(zip(data["keys"].tolist(), data["vectors"], strict=True))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                log.warning("Кэш %s повреждён, пересчитаю", self._path.name)

    def query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]

    def documents(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha1(text.encode()).hexdigest() for text in texts]
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in self._cache}
        if missing:
            vectors = self._encode(list(missing.values()))
            self._cache.update(zip(missing, vectors, strict=True))
        # Храним только актуальные тексты, иначе кэш растёт с каждой правкой конспекта
        self._cache = {key: self._cache[key] for key in keys}
        if missing:
            self._path.parent.mkdir(exist_ok=True)
            # Через временный файл: программу могут закрыть на середине записи
            temporary = self._path.with_suffix(".tmp.npz")
            np.savez(temporary, keys=list(self._cache), vectors=list(self._cache.values()))
            temporary.replace(self._path)
        return np.stack([self._cache[key] for key in keys])

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.stack(list(self._model.embed(texts)))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@dataclass
class SearchResult:
    card: Card | None
    confidence: float
    confident: bool
    related: list[str]
    chunks: list[Chunk]
    grounded: bool  # есть ли в конспекте ответ; иначе модель отвечает по памяти
    elapsed_ms: int
    neighbors: list[Card] = field(default_factory=list)  # ближайшие карточки: справка для модели


def _card_body(card: Card) -> str:
    """Текст ответа без формул для поиска по смыслу, когда вопрос перефразирован."""
    raw = " ".join([card.say, *card.bullets, *card.use])
    return re.sub(r"\s+", " ", _INLINE_MATH.sub("", _MATH.sub("", raw))).strip()


def _passages(chunk: Chunk, size: int = 350) -> list[str]:
    """Модель видит 128 токенов, поэтому длинный чанк кодируем кусками."""
    clean = re.sub(r"\s+", " ", _INLINE_MATH.sub("", _MATH.sub("", chunk.text)))
    parts = [clean[i : i + size] for i in range(0, len(clean), size)] or [""]
    return [f"{chunk.title}. {part}" for part in parts]


def _confidence(
    index: Bm25,
    vectors: list[np.ndarray],
    tokens: list[str],
    query: np.ndarray,
    meaning: float = 0.5,
) -> np.ndarray:
    """Смысл вместе со словами: одни эмбеддинги путают «теорему Гаусса» с «теоремой Пифагора»."""
    similarity = np.array([(v @ query).max() for v in vectors])
    return meaning * similarity + (1 - meaning) * index.coverage(tokens)


class Retriever:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._embedder = Embedder(settings.embed_model)
        self.reload()

    def reload(self) -> None:
        cards = [*_load_cards(self._settings.cards_path), *_load_cards(self._settings.topics_path)]
        path = self._settings.knowledge_path
        if path.exists():
            chunks = split_markdown(path.read_text(encoding="utf-8"))
        else:
            log.warning("Конспект %s не найден", path)
            chunks = []

        texts, owners = [], []
        for i, card in enumerate(cards):
            body = _card_body(card)
            variants = [card.title, f"{card.title}. {', '.join(card.keywords)}", *card.keywords]
            if body:
                variants.append(f"{card.title}. {body[:350]}")
            for text in variants:
                texts.append(text)
                owners.append(("card", i))
        for i, chunk in enumerate(chunks):
            for name in (chunk.title, *chunk.aliases):
                texts.append(name)
                owners.append(("heading", i))
            for text in _passages(chunk):
                texts.append(text)
                owners.append(("chunk", i))

        vectors = self._embedder.documents(texts) if texts else np.zeros((0, 1))
        self._card_vectors = _group(vectors, owners, "card", len(cards))
        self._chunk_vectors = _group(vectors, owners, "chunk", len(chunks))
        self._heading_vectors = _group(vectors, owners, "heading", len(chunks))
        self._heading_index = Bm25([tokenize(" ".join([c.title, *c.aliases])) for c in chunks])
        self._card_index = Bm25([tokenize(f"{c.title} {' '.join(c.keywords)}") for c in cards])
        self._chunk_index = Bm25(
            [tokenize(f"{c.heading} {c.heading} {' '.join(c.aliases)} {c.text}") for c in chunks]
        )
        self.cards, self.chunks = cards, chunks
        log.info("База: %d карточек, %d фрагментов конспекта", len(cards), len(chunks))

    def search(self, question: str, top_chunks: int = 3) -> SearchResult:
        started = time.perf_counter()
        tokens = tokenize(question)
        vector = self._embedder.query(question)

        card, confidence, confident, related = None, 0.0, False, []
        neighbors: list[Card] = []
        if self.cards:
            confidences = _confidence(
                self._card_index, self._card_vectors, tokens, vector, CARD_MEANING
            )
            order = np.argsort(-confidences)
            best = int(order[0])
            card, confidence = self.cards[best], float(confidences[best])
            confident = confidence >= self._settings.card_threshold
            if confident and self.chunks:
                # «Первое начало» похоже на карточку «Второе начало», но если в конспекте
                # есть раздел с точным названием, карточка — ложное совпадение
                headings = _confidence(self._heading_index, self._heading_vectors, tokens, vector)
                confident = float(headings.max()) <= confidence + HEADING_MARGIN
            related = self._related(best, order, confidences, confident)
            neighbors = [self.cards[i] for i in order[:3] if confidences[i] > 0.45]
        chunks = [self.chunks[i] for i in self._rank_chunks(tokens, vector)[:top_chunks]]
        grounded = bool(self.chunks) and GROUNDED <= float(
            _confidence(self._chunk_index, self._chunk_vectors, tokens, vector).max()
        )
        return SearchResult(
            card=card,
            confidence=round(confidence, 3),
            confident=confident,
            related=related,
            chunks=chunks,
            grounded=grounded,
            elapsed_ms=round((time.perf_counter() - started) * 1000),
            neighbors=neighbors,
        )

    def _rank_chunks(self, tokens: list[str], vector: np.ndarray) -> list[int]:
        if not self.chunks:
            return []
        similarity = np.array([(v @ vector).max() for v in self._chunk_vectors])
        # Reciprocal rank fusion: шкалы BM25 и косинуса несравнимы, а ранги сравнимы
        fused = np.zeros(len(self.chunks))
        for scores in (self._chunk_index.scores(tokens), similarity):
            for rank, i in enumerate(np.argsort(-scores)):
                if scores[i] > 0:
                    fused[i] += 1 / (60 + rank)
        return [int(i) for i in np.argsort(-fused) if fused[i] > 0]

    def _related(self, best, order, confidences, confident, limit: int = 4) -> list[str]:
        """Явные связи из карточки, затем соседи по смыслу."""
        if not confident:
            return [self.cards[i].title for i in order[:limit] if confidences[i] > 0.3]
        titles = list(self.cards[best].related)
        center = self._card_vectors[best][0]
        nearness = np.array([v[0] @ center for v in self._card_vectors])
        for i in np.argsort(-nearness):
            title = self.cards[i].title
            if i != best and nearness[i] > 0.45 and title not in titles:
                titles.append(title)
        return titles[:limit]


def _load_cards(path: Path) -> list[Card]:
    if not path.exists():
        log.warning("Файл карточек %s не найден", path)
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: очікується JSON-масив карток")
    try:
        return [Card.parse(raw) for raw in data]
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _group(vectors: np.ndarray, owners: list, kind: str, count: int) -> list[np.ndarray]:
    rows: list[list[int]] = [[] for _ in range(count)]
    for row, (owner_kind, i) in enumerate(owners):
        if owner_kind == kind:
            rows[i].append(row)
    return [vectors[r] for r in rows]


if __name__ == "__main__":
    import sys

    retriever = Retriever(load_settings())
    for query in sys.argv[1:]:
        found = retriever.search(query)
        mark = "КАРТОЧКА" if found.confident else "LLM"
        print(f"\n{query}\n  {mark} {found.confidence:.2f} · {found.elapsed_ms} мс")
        print(f"  карточка: {found.card.title if found.card else '—'}")
        print(f"  конспект: {' | '.join(c.heading for c in found.chunks)}")
