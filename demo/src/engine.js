// Shirube のブラウザ版エンジン（Python版と同じ結果になるように移植したもの）。
// - textutil.py   : 正規化・BM25用の分かち書き・文分割・数字の取り出し・文字bi-gram
// - bm25.py       : BM25
// - fusion.py     : RRF（順位の統合）
// - chunking.py   : 構造を保つチャンク分割（アップロードした文書用）
// - embeddings.py : 静的埋め込み（Ruri v3 の蒸留。SentencePiece Unigram で分けて、語のベクトルを平均）
// - pipeline.py   : 1段目の検索（BM25・ベクトル・ハイブリッド）。リランクと回答は画面側（Claude）で行う
// - grounding.py  : 根拠の検証
// 同じ入力で Python と同じ結果になるかは demo/parity_test.mjs で確かめる。

const SPLIT = /[\s、。，．,・「」『』（）()【】\[\]{}<>＜＞!！?？:：;；\/／\\"'`~〜…|＝=＊*#＃—―_]+/u;
const ASCII_WORD = /[a-z0-9]+(?:[-.][a-z0-9]+)*/g;
const NUM_WITH_COMMA = /(?<=\d),(?=\d{3})/g;
const SENT_END = /(?<=[。！？!?])\s*|\n+/u;
const NUMBER = /(\d+(?:\.\d+)?)\s*(万|千)?\s*(円|日|時間|分|年|か月|ヶ月|カ月|週|件|人|回|km|文字|%|営業日)?/g;
const KANJI_NUM = { 万: 10000, 千: 1000 };

export function normalize(text) {
  return text.normalize("NFKC").toLowerCase().replace(NUM_WITH_COMMA, "");
}

function cjkBigrams(out, text) {
  for (let run of text.split("-")) {
    run = run.trim();
    const cs = Array.from(run);
    if (cs.length === 1) out.push(cs[0]);
    else for (let i = 0; i + 1 < cs.length; i++) out.push(cs[i] + cs[i + 1]);
  }
}

export function tokenize(text) {
  const out = [];
  for (const seg of normalize(text).split(SPLIT)) {
    if (!seg) continue;
    let pos = 0;
    for (const m of seg.matchAll(ASCII_WORD)) {
      cjkBigrams(out, seg.slice(pos, m.index));
      const word = m[0];
      out.push(word);
      if (word.includes("-") || word.includes(".")) for (const p of word.split(/[-.]/)) if (p) out.push(p);
      pos = m.index + word.length;
    }
    cjkBigrams(out, seg.slice(pos));
  }
  return out;
}

export function charBigrams(text) {
  const t = Array.from(normalize(text).split(SPLIT).join(""));
  const s = new Set();
  if (t.length > 1) for (let i = 0; i + 1 < t.length; i++) s.add(t[i] + t[i + 1]);
  else if (t.length === 1) s.add(t[0]);
  return s;
}

export function splitSentences(text) {
  return text.split(SENT_END).map((s) => (s || "").trim()).filter(Boolean);
}

export function numbersWithUnits(text) {
  const out = new Set();
  for (const m of normalize(text).matchAll(NUMBER)) {
    let unit = m[3] || "";
    const value = parseFloat(m[1]) * (m[2] ? KANJI_NUM[m[2]] : 1);
    unit = { ヶ月: "か月", カ月: "か月" }[unit] || unit;
    out.add(String(value) + unit);
  }
  return out;
}

// ---- BM25 ----
function counter(tokens) {
  const m = new Map();
  for (const t of tokens) m.set(t, (m.get(t) || 0) + 1);
  return m;
}

export class BM25 {
  constructor(texts, k1 = 1.2, b = 0.75) {
    if (!texts.length) throw new Error("検索の対象になる文書がありません");
    this.k1 = k1;
    this.b = b;
    this.docs = texts.map((t) => counter(tokenize(t)));
    this.lengths = this.docs.map((d) => [...d.values()].reduce((a, v) => a + v, 0));
    this.avgLen = this.lengths.reduce((a, v) => a + v, 0) / this.lengths.length || 1;
    const df = new Map();
    for (const d of this.docs) for (const t of d.keys()) df.set(t, (df.get(t) || 0) + 1);
    const n = texts.length;
    this.idf = new Map();
    for (const [t, f] of df) this.idf.set(t, Math.log(1 + (n - f + 0.5) / (f + 0.5)));
  }
  score(queryTokens, i) {
    const doc = this.docs[i];
    const norm = this.k1 * (1 - this.b + (this.b * this.lengths[i]) / this.avgLen);
    let s = 0;
    for (const t of counter(queryTokens).keys()) {
      const tf = doc.get(t);
      if (tf) s += (this.idf.get(t) * tf * (this.k1 + 1)) / (tf + norm);
    }
    return s;
  }
  search(query, k = 20) {
    const q = tokenize(query);
    if (!q.length) return [];
    const scored = [];
    for (let i = 0; i < this.docs.length; i++) {
      const s = this.score(q, i);
      if (s > 0) scored.push([i, s]);
    }
    scored.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    return scored.slice(0, k);
  }
}

export function rrf(rankings, k = 60, weights = {}) {
  const scores = new Map();
  for (const [name, ranked] of Object.entries(rankings)) {
    const w = weights[name] ?? 1.0;
    ranked.forEach((idx, r) => scores.set(idx, (scores.get(idx) || 0) + w / (k + r + 1)));
  }
  return [...scores.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
}

// ---- SentencePiece Unigram（HuggingFace tokenizers と同じ手順）----
export class UnigramTokenizer {
  constructor(pieces, scores, { unkId = 0, added = [] } = {}) {
    this.pieces = pieces;
    this.scores = scores;
    this.unkId = unkId;
    this.ids = new Map();
    let minScore = Infinity;
    this.maxLen = 1;
    for (let i = 0; i < pieces.length; i++) {
      this.ids.set(pieces[i], i);
      if (scores[i] < minScore) minScore = scores[i];
      const n = Array.from(pieces[i]).length;
      if (n > this.maxLen) this.maxLen = n;
    }
    this.unkScore = minScore - 10.0;
    this.added = added.slice().sort((a, b) => b[0].length - a[0].length); // [[文字列, id]]（長いもの優先）
  }

  _viterbi(text) {
    const cs = Array.from(text);
    const n = cs.length;
    const best = new Array(n + 1);
    best[0] = { score: 0, start: -1, id: -1 };
    for (let start = 0; start < n; start++) {
      const base = best[start].score;
      let single = false;
      let piece = "";
      for (let len = 1; len <= this.maxLen && start + len <= n; len++) {
        piece += cs[start + len - 1];
        const id = this.ids.get(piece);
        if (id === undefined) continue;
        const cand = this.scores[id] + base;
        const node = best[start + len];
        if (!node || cand > node.score) best[start + len] = { score: cand, start, id };
        if (len === 1) single = true;
      }
      if (!single) {
        const cand = this.unkScore + base;
        const node = best[start + 1];
        if (!node || cand > node.score) best[start + 1] = { score: cand, start, id: this.unkId };
      }
    }
    // 後ろからたどる。連続する未知の文字は1つにまとめる（fuse_unk）
    const out = [];
    let unk = [];
    let end = n;
    while (end > 0) {
      const node = best[end];
      const s = cs.slice(node.start, end).join("");
      if (node.id === this.unkId) unk.push(s);
      else {
        if (unk.length) out.push(unk.reverse().join("")), (unk = []);
        out.push(s);
      }
      end = node.start;
    }
    if (unk.length) out.push(unk.reverse().join(""));
    return out.reverse();
  }

  _model(text) {
    const ids = [];
    for (const s of this._viterbi(text)) {
      const id = this.ids.get(s);
      if (id !== undefined) {
        ids.push(id);
        continue;
      }
      // 語彙にない文字列 → UTF-8 のバイト（<0xE3> など）に分ける（byte_fallback）
      const bytes = [...new TextEncoder().encode(s)].map((b) => this.ids.get(`<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`));
      if (bytes.every((x) => x !== undefined)) ids.push(...bytes);
      else ids.push(this.unkId);
    }
    return ids;
  }

  encode(text) {
    text = text.normalize("NFKC");
    const ids = [];
    let rest = text;
    while (rest.length) {
      let at = -1;
      let hit = null;
      for (const [s, id] of this.added) {
        const i = rest.indexOf(s);
        if (i >= 0 && (at < 0 || i < at)) (at = i), (hit = [s, id]);
      }
      const seg = at < 0 ? rest : rest.slice(0, at);
      if (seg) ids.push(...this._model(seg.replace(/ /g, "▁")));
      if (at < 0) break;
      ids.push(hit[1]);
      rest = rest.slice(at + hit[0].length);
    }
    return ids;
  }
}

export class StaticEmbedder {
  constructor({ table, scales, rowOf, dims, tokenizer, name }) {
    this.table = table; // Int8Array（rows × dims）
    this.scales = scales; // Float32Array（dims）
    this.rowOf = rowOf; // Int32Array（語のid → 表の行。-1は使わない語）
    this.dim = dims;
    this.tokenizer = tokenizer;
    this.name = name || `static-ruri-v3-30m-${dims}d`;
  }
  embed(text) {
    const d = this.dim;
    const sum = new Float64Array(d);
    let n = 0;
    for (const id of this.tokenizer.encode(text)) {
      const row = this.rowOf[id];
      if (row === undefined || row < 0) continue;
      const off = row * d;
      for (let j = 0; j < d; j++) sum[j] += this.table[off + j] * this.scales[j];
      n++;
    }
    const v = new Float32Array(d);
    if (!n) return v;
    let norm = 0;
    for (let j = 0; j < d; j++) norm += (sum[j] / n) ** 2;
    norm = Math.sqrt(norm) || 1;
    for (let j = 0; j < d; j++) v[j] = sum[j] / n / norm;
    return v;
  }
}

// ---- 文書とチャンク ----
const HEADING = /^(#{1,6})\s+(.+?)\s*$/;
const ARTICLE = /第\s*(\d+)\s*条/;
const QA = /^Q\s*(\d+)/i;
const NUMBERED = /^(\d+)[.．、]/;
const clen = (s) => Array.from(s).length;
const splitLines = (t) => {
  const lines = t.split(/\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/);
  if (lines.length && lines[lines.length - 1] === "") lines.pop();
  return lines;
};

export function docIdFromName(name) {
  const stem = name.replace(/\.[^.]+$/, "");
  return stem.replace(/^\d+[_-]/, "") || stem;
}

export function parseMarkdown(text, docId) {
  const meta = {};
  const m = text.match(/^---\n([\s\S]*?)\n---\n/);
  if (m) {
    for (const line of splitLines(m[1])) {
      const i = line.indexOf(":");
      if (i >= 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim();
    }
    text = text.slice(m[0].length);
  }
  let title = meta.title || "";
  if (!title) {
    const h1 = text.match(/^#\s+(.+)$/m);
    title = h1 ? h1[1].trim() : docId;
  }
  return { doc_id: docId, title, text: text.trim() + "\n", meta };
}

function sectionKey(heading, fallback) {
  let m;
  if ((m = heading.match(ARTICLE))) return `a${parseInt(m[1], 10)}`;
  if ((m = heading.match(QA))) return `q${parseInt(m[1], 10)}`;
  if ((m = heading.match(NUMBERED))) return `s${parseInt(m[1], 10)}`;
  return `h${fallback}`;
}

function walkSections(doc) {
  const out = [];
  const stack = [];
  let body = [];
  const used = new Set();
  const flush = () => {
    if (!body.some((l) => l.trim())) return;
    const crumbs = stack.filter(([lvl]) => lvl > 1).map(([, h]) => h);
    let key = crumbs.length ? sectionKey(crumbs[crumbs.length - 1], out.length + 1) : "intro";
    while (used.has(key)) key += "x";
    used.add(key);
    out.push({ section_id: `${doc.doc_id}:${key}`, crumbs, lines: [...body] });
  };
  for (const line of splitLines(doc.text)) {
    const m = line.match(HEADING);
    if (!m) {
      body.push(line);
      continue;
    }
    flush();
    body = [];
    const level = m[1].length;
    while (stack.length && stack[stack.length - 1][0] >= level) stack.pop();
    stack.push([level, m[2].trim()]);
  }
  flush();
  return out;
}

const render = (b) => b.lines.join("\n");

function parseBlocks(lines) {
  const blocks = [];
  let cur = null;
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) {
      cur = null;
      continue;
    }
    const stripped = line.trimStart();
    let kind;
    if (stripped.startsWith("|")) kind = "table";
    else if (/^([-*+]|\d+[.)])\s+/.test(stripped) || (cur && cur.kind === "list" && (line.startsWith("  ") || line.startsWith("\t")))) kind = "list";
    else kind = "paragraph";
    if (cur && cur.kind === kind && (kind === "table" || kind === "list")) cur.lines.push(line);
    else blocks.push((cur = { kind, lines: [line] }));
  }
  return blocks;
}

function splitTable(block, maxChars) {
  if (clen(render(block)) <= maxChars || block.lines.length <= 3) return [block];
  const header = block.lines.slice(0, 2);
  const out = [];
  let cur = [...header];
  for (const row of block.lines.slice(2)) {
    if (clen([...cur, row].join("\n")) > maxChars && cur.length > 2) {
      out.push({ kind: "table", lines: cur });
      cur = [...header];
    }
    cur.push(row);
  }
  out.push({ kind: "table", lines: cur });
  return out;
}

function pack(blocks, maxChars) {
  const expanded = blocks.flatMap((b) => (b.kind === "table" ? splitTable(b, maxChars) : [b]));
  const groups = [];
  let cur = [];
  let size = 0;
  for (const b of expanded) {
    const n = clen(render(b));
    if (cur.length && size + n + 1 > maxChars) {
      groups.push(cur);
      cur = [];
      size = 0;
    }
    cur.push(b);
    size += n + 1;
  }
  if (cur.length) groups.push(cur);
  return groups;
}

export function chunkPath(c) {
  const crumbs = c.breadcrumb.join(" > ");
  return `『${c.doc_title}』` + (crumbs ? ` ${crumbs}` : "") + (c.part > 1 ? "（続き）" : "");
}

export function structureChunks(doc, maxChars = 700) {
  const chunks = [];
  for (const sec of walkSections(doc)) {
    const groups = pack(parseBlocks(sec.lines), maxChars);
    groups.forEach((group, gi) => {
      const c = {
        chunk_id: groups.length === 1 ? sec.section_id : `${sec.section_id}#${gi + 1}`,
        section_id: sec.section_id,
        doc_id: doc.doc_id,
        doc_title: doc.title,
        breadcrumb: sec.crumbs,
        text: group.map(render).join("\n\n"),
        contact: doc.meta.contact || "",
        part: gi + 1,
      };
      c.path = chunkPath(c);
      chunks.push(c);
    });
  }
  return chunks;
}

export function indexText(chunk, context = null, structure = true) {
  const parts = [];
  if (context) parts.push(context);
  if (structure) parts.push(chunk.path);
  parts.push(chunk.text);
  return parts.join("\n");
}

// ---- 1段目の検索 ----
export const DEFAULT_CONFIG = { mode: "hybrid", use_context: true, structure: true, k_candidates: 20, k_final: 5, rrf_k: 60 };
const round = (x, n) => Math.round(x * 10 ** n) / 10 ** n;
const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

export class Retriever {
  constructor(chunks, contexts, embedder) {
    this.chunks = chunks;
    this.contexts = contexts || {};
    this.embedder = embedder;
    this._bm25 = new Map();
    this._vec = new Map();
  }
  addChunks(chunks, contexts) {
    this.chunks = this.chunks.filter((c) => !chunks.some((n) => n.doc_id === c.doc_id)).concat(chunks);
    Object.assign(this.contexts, contexts);
    this._bm25.clear();
    this._vec.clear();
  }
  indexTexts(useContext, structure) {
    return this.chunks.map((c) => indexText(c, useContext ? this.contexts[c.chunk_id] : null, structure));
  }
  bm25(cfg) {
    const key = `${cfg.use_context}|${cfg.structure}`;
    if (!this._bm25.has(key)) this._bm25.set(key, new BM25(this.indexTexts(cfg.use_context, cfg.structure)));
    return this._bm25.get(key);
  }
  vectors(cfg) {
    const key = `${cfg.use_context}|${cfg.structure}`;
    if (!this._vec.has(key)) this._vec.set(key, this.indexTexts(cfg.use_context, cfg.structure).map((t) => this.embedder.embed(t)));
    return this._vec.get(key);
  }
  denseSearch(q, cfg) {
    const vecs = this.vectors(cfg);
    const sims = vecs.map((v, i) => {
      let s = 0;
      for (let j = 0; j < v.length; j++) s += v[j] * q[j];
      return [i, s];
    });
    sims.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    return sims.slice(0, cfg.k_candidates);
  }
  search(query, cfgIn = {}) {
    const cfg = { ...DEFAULT_CONFIG, ...cfgIn };
    const trace = { query, config: cfg, bm25: [], dense: [], fused: [], timings_ms: {} };
    const rankings = {};
    const bmRank = new Map();
    const deRank = new Map();
    if (cfg.mode === "bm25" || cfg.mode === "hybrid") {
      const t = now();
      const res = this.bm25(cfg).search(query, cfg.k_candidates);
      trace.timings_ms.bm25 = now() - t;
      rankings.bm25 = res.map(([i]) => i);
      res.forEach(([i], r) => bmRank.set(i, r + 1));
      trace.bm25 = res.map(([i, s]) => [this.chunks[i].chunk_id, round(s, 3)]);
    }
    if (cfg.mode === "dense" || cfg.mode === "hybrid") {
      const t = now();
      const res = this.denseSearch(this.embedder.embed(query), cfg);
      trace.timings_ms.dense = now() - t;
      rankings.dense = res.map(([i]) => i);
      res.forEach(([i], r) => deRank.set(i, r + 1));
      trace.dense = res.map(([i, s]) => [this.chunks[i].chunk_id, round(s, 4)]);
    }
    const fused = rrf(rankings, cfg.rrf_k).slice(0, cfg.k_candidates);
    trace.fused = fused.map(([i, s]) => [this.chunks[i].chunk_id, round(s, 5)]);
    const hits = fused.map(([i, s]) => ({ chunk: this.chunks[i], score: s, bm25_rank: bmRank.get(i) ?? null, dense_rank: deRank.get(i) ?? null }));
    return { hits, trace };
  }
}

// ---- 根拠の検証 ----
export const LOW_SUPPORT = 0.35;

export function verify(sentences, retrieved) {
  const byId = new Map(retrieved.map((c) => [c.chunk_id, c]));
  return sentences.map((s) => {
    const issues = [];
    const known = s.chunk_ids.filter((id) => byId.has(id));
    const unknown = s.chunk_ids.filter((id) => !byId.has(id));
    if (!s.chunk_ids.length) issues.push("引用がありません");
    if (unknown.length) issues.push(`検索結果にない引用: ${unknown.join(", ")}`);
    const source = known.map((id) => indexText(byId.get(id))).join("\n");
    if (known.length) {
      const srcNums = numbersWithUnits(source);
      const missing = [...numbersWithUnits(s.text)].filter((x) => !srcNums.has(x)).sort();
      if (missing.length) issues.push(`引用元にない数字: ${missing.join(", ")}`);
    }
    const sb = charBigrams(s.text);
    const src = charBigrams(source);
    let inter = 0;
    for (const b of sb) if (src.has(b)) inter++;
    const support = sb.size && known.length ? inter / sb.size : 0;
    if (known.length && support < LOW_SUPPORT) issues.push(`引用元との重なりが少ない（${Math.round(support * 100)}%）`);
    return { text: s.text, chunk_ids: s.chunk_ids, support: round(support, 3), issues };
  });
}

// ---- 読み込み ----
// 公開先はバイナリの形式を配れないため、数値の表は Base64 の文字で置いてある
function fromBase64(bytes) {
  const bin = atob(new TextDecoder().decode(bytes).trim());
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export async function loadModel(fetchBytes, base = "model/") {
  const text = (b) => new TextDecoder().decode(b);
  const [meta, pieces, scores, table, scales, rowOf, added] = await Promise.all([
    fetchBytes(base + "meta.json").then((b) => JSON.parse(text(b))),
    fetchBytes(base + "pieces.txt").then((b) => text(b).split("\n")),
    fetchBytes(base + "scores.f64.b64.txt").then((b) => new Float64Array(fromBase64(b).buffer)),
    fetchBytes(base + "embeddings.i8.b64.txt").then((b) => new Int8Array(fromBase64(b).buffer)),
    fetchBytes(base + "scales.f32.b64.txt").then((b) => new Float32Array(fromBase64(b).buffer)),
    fetchBytes(base + "row_of.i32.b64.txt").then((b) => new Int32Array(fromBase64(b).buffer)),
    fetchBytes(base + "added.json").then((b) => JSON.parse(text(b))),
  ]);
  const tokenizer = new UnigramTokenizer(pieces, scores, { unkId: meta.unk_id ?? 0, added });
  return new StaticEmbedder({ table, scales, rowOf, dims: meta.dims, tokenizer });
}
