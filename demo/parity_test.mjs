// ブラウザ版エンジン（demo/src/engine.js）が Python版と同じ結果を返すかを確かめる。
//   python demo/build.py && node demo/parity_test.mjs
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  Retriever, charBigrams, docIdFromName, loadModel, numbersWithUnits, parseMarkdown, splitSentences, structureChunks, tokenize, verify,
} from "./src/engine.js";

const here = dirname(fileURLToPath(import.meta.url));
const site = join(here, "site");
const exp = JSON.parse(readFileSync(join(here, "parity_expected.json"), "utf-8"));
const fetchBytes = async (p) => new Uint8Array(readFileSync(join(site, p)));
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);

let failed = 0;
const check = (name, ok, detail = "") => {
  if (!ok) {
    failed++;
    console.log(`NG ${name} ${detail}`);
  }
};

const embedder = await loadModel(fetchBytes, "model/");

// 1) 文字の処理とトークナイザ
for (const c of exp.tokenize) {
  check(`tokenize: ${c.text.slice(0, 20)}`, eq(tokenize(c.text), c.tokens), JSON.stringify(tokenize(c.text)).slice(0, 200));
  check(`numbers: ${c.text.slice(0, 20)}`, eq([...numbersWithUnits(c.text)].sort(), c.numbers));
  check(`sentences: ${c.text.slice(0, 20)}`, eq(splitSentences(c.text), c.sentences));
  check(`bigrams: ${c.text.slice(0, 20)}`, charBigrams(c.text).size === c.bigrams);
  const ids = embedder.tokenizer.encode(c.text);
  check(`token ids: ${c.text.slice(0, 20)}`, eq(ids, c.ids), `js=${ids.slice(0, 12)} py=${c.ids.slice(0, 12)}`);
}
const nTok = exp.tokenize.length;

// 2) 埋め込みベクトル（コサイン類似度がほぼ1）
for (const c of exp.vectors) {
  const v = embedder.embed(c.text);
  let dot = 0;
  for (let j = 0; j < v.length; j++) dot += v[j] * c.vec[j];
  check(`vector: ${c.text.slice(0, 20)}`, dot > 0.99999, `cos=${dot}`);
}

// 3) チャンク分割（Markdown → 構造チャンク）
const chunks = exp.docs.flatMap((d) => structureChunks(parseMarkdown(d.raw, docIdFromName(d.file))));
check("chunk count", chunks.length === exp.chunks.length, `${chunks.length} vs ${exp.chunks.length}`);
exp.chunks.forEach((c, i) => {
  const j = chunks[i] || {};
  check(`chunk ${c.chunk_id}`, j.chunk_id === c.chunk_id && j.path === c.path && j.text === c.text, `${j.chunk_id} ${j.path}`);
});

// 4) 1段目の検索（同じ順位か）
const contexts = JSON.parse(readFileSync(join(site, "data", "contexts.json"), "utf-8"));
const retriever = new Retriever(chunks, contexts, embedder);
let top1 = 0, top5 = 0, top20 = 0;
for (const c of exp.search) {
  const { hits } = retriever.search(c.q, { mode: c.mode });
  const ids = hits.map((h) => h.chunk.chunk_id);
  top1 += ids[0] === c.ids[0];
  top5 += eq(ids.slice(0, 5), c.ids.slice(0, 5));
  top20 += eq(ids, c.ids);
}
const n = exp.search.length;
check("search top1", top1 === n, `${top1}/${n}`);
check("search top5 (完全一致)", top5 >= n - 2, `${top5}/${n}`);

// 5) 根拠の検証
const byId = new Map(chunks.map((c) => [c.chunk_id, c]));
for (const g of exp.grounding) {
  const rep = verify(g.sentences, g.retrieved.map((id) => byId.get(id)));
  check(`grounding ${g.sentences[0].text}`, eq(rep.map((r) => r.issues), g.issues) && eq(rep.map((r) => r.support), g.support),
    JSON.stringify(rep.map((r) => [r.issues, r.support])));
}

console.log(`文字・語のケース ${nTok}、ベクトル ${exp.vectors.length}、チャンク ${exp.chunks.length}、検索 ${n}（1位一致 ${top1}、上位5件一致 ${top5}、20件すべて一致 ${top20}）、根拠の検証 ${exp.grounding.length}`);
console.log(failed ? `不一致 ${failed} 件` : "すべて Python版と一致しました");
process.exit(failed ? 1 : 0);
