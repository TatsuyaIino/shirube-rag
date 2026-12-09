# Shirube — a RAG assistant that answers from company rules, with citations

[日本語](README.md) | English

[![ci](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/ci.yml)
[![pages](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/pages.yml/badge.svg)](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/pages.yml)
[![demo](https://img.shields.io/badge/demo-GitHub%20Pages-c8401f)](https://tatsuyaiino.github.io/shirube-rag/)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Shirube ("signpost" in Japanese) searches internal rules and manuals and answers employees' questions **with citations to the exact article**.
Beyond producing a plausible answer, it lets you see **what happened at each retrieval stage** and **whether the answer is actually grounded in the sources**.

> A personal portfolio project, designed, built and evaluated with the help of generative AI (Claude).
> The documents and the evaluation set describe a fictional company, "Minato Soft" (10 Japanese policy documents).

**▶ Live demo: <https://tatsuyaiino.github.io/shirube-rag/>** (no sign-in, works on desktop and phones; extractive mode, no LLM). The demo UI is in Japanese.

![Ask screen: answer with citations and the rank flow of candidates](docs/images/demo-ask.png)

## Highlights

- **Measured, not guessed**: the share of questions where the right article is ranked first (Hit@1) rises from **0.722** with a common baseline (fixed-size chunks + keyword search) to **0.963** with the full pipeline (54 questions).
- **Answers are checked**: every answer sentence must cite a source; code then verifies that each citation exists, that every number appears in the cited text, and that the sentence overlaps the source. Out-of-scope questions get "not found in the rules".
- **Tests and CI**: 46 tests (API, retrieval, answer verification, evaluation, browser parity), run on GitHub Actions for Python 3.11–3.13, plus a Docker build and API smoke test.
- **A demo that runs entirely in the browser**: the search engine was ported to JavaScript, and an automated test confirms that it returns exactly the same rankings as the Python version for all 192 searches.
- **Negative results recorded too**: e.g. fusing keyword search with equal weight into a strong dense retriever made results worse.

## Contents

1. [Demo](#demo)
2. [Architecture](#architecture)
3. [Tech stack](#tech-stack)
4. [Retrieval results](#retrieval-results)
5. [How it is evaluated](#how-it-is-evaluated)
6. [Automated tests](#automated-tests)
7. [Usage (CLI, API, Docker)](#usage-cli-api-docker)
8. [Not yet verified, and current limits](#not-yet-verified-and-current-limits)
9. [Design decisions (FAQ)](#design-decisions-faq)
10. [Repository layout](#repository-layout)
11. [License and credits](#license-and-credits)

## Demo

**Live demo: <https://tatsuyaiino.github.io/shirube-rag/>** (no sign-in; works on desktop and phones)

> [!NOTE]
> The public demo runs in **extractive mode and never calls an LLM such as the Claude API**. Keyword search, vector search, RRF fusion and the grounding check all run inside your browser, and answers are the sentences from the top articles that are closest to the question (no server, no API key). Nothing you type is sent anywhere.
> Without a reranker, the public demo also cannot decline out-of-scope questions: it shows the closest articles even for questions the rules do not cover. Reranking and answers by Claude (including that out-of-scope check) are only available in the version hosted on claude.ai (private).

On every push to main, GitHub Actions (`.github/workflows/pages.yml`) builds the demo with `python demo/build.py --public` and publishes it to GitHub Pages.

### Run it locally (about a minute)

```bash
git clone https://github.com/TatsuyaIino/shirube-rag.git
cd shirube-rag
pip install -e .
python demo/build.py --public              # builds the same page as the public demo (extractive mode) into demo/site
python -m http.server 8000 -d demo/site    # then open http://localhost:8000
```

### What each screen shows

| Screen | What you see |
|---|---|
| Ask | After you ask, the chart on the right shows candidates moving through keyword search → vector search → RRF fusion → the five passed to the answer. Vermilion marks the articles the answer cites; clicking a citation stamp highlights the source article (tables included). |
| Evaluation | Results for 16 configurations (Hit@1, Recall@5, time per question). "Measure stage 1" re-runs the browser engine on the spot and shows it matches the Python numbers. |
| How it works | The six stages (split, add context, search two ways, fuse, rerank, answer and verify), each with what it changed in the numbers. |
| Documents | The article-level chunks and the "context" sentences added to the index. You can add your own .md / .txt and ask about it right away. |
| Code | The main source files, readable in the page. |

<p>
<img src="docs/images/demo-eval.png" alt="Evaluation screen" width="49%">
<img src="docs/images/demo-how.png" alt="How-it-works screen" width="49%">
</p>
<p>
<img src="docs/images/demo-docs.png" alt="Documents and chunks screen" width="49%">
<img src="docs/images/demo-mobile.png" alt="Mobile layout" width="22%">
</p>

All screenshots were taken from the public demo (extractive mode, no LLM call). The interface is in Japanese.

## Architecture

```mermaid
flowchart LR
  subgraph Indexing (only when documents change)
    D[Documents<br/>.md / .txt / .pdf] --> C[Structure-aware chunks<br/>one per article, tables kept whole]
    C --> X[Add context<br/>Contextual Retrieval: LLM, cached]
    X --> B[(BM25<br/>ASCII words + Japanese character bigrams)]
    X --> V[(Vectors<br/>Ruri v3)]
  end
  Q[Question] --> B
  Q --> V
  B --> F[RRF fusion]
  V --> F
  F --> R[Rerank<br/>cross-encoder / LLM]
  R -- low score --> N[Not found in the rules<br/>+ who to contact]
  R --> G[Answer<br/>top 5 only, a citation per sentence]
  G --> K[Grounding check<br/>citations, numbers, overlap]
  K --> A[Answer + citations + needs-review flag]
```

| Stage | What it does | Why | Main code |
|---|---|---|---|
| Structure-aware chunking | Walks the Markdown heading tree and makes one chunk per article (Article N, Q N). Tables and list items are never split | Fixed-size chunks separate table headers from their numbers; article-level chunks are also the natural unit to cite | `shirube/chunking.py` |
| Context | An LLM writes one or two sentences per chunk: which rule and article it is, what it governs, and paraphrases employees might use | "Apply at least 5 business days ahead" alone does not say *what* to apply for; employees use different words than the rules | `shirube/contextual.py` |
| Hybrid search | BM25 and vector search each return 20 candidates | BM25 is strong on codes like "E-809" and article numbers; vectors are strong on paraphrases | `shirube/bm25.py`, `shirube/embeddings.py` |
| RRF | Fuses the two rankings with Σ 1/(60 + rank) | Scores on different scales can be combined by rank alone | `shirube/fusion.py` |
| Rerank | Re-scores the 20 candidates paired with the question; a low top score means "not found" | Stage one embeds question and documents separately for speed and misses fine distinctions | `shirube/rerank.py` |
| Answer and verify | Only the top 5 go to the LLM, which must answer in JSON with a source label per sentence; citations, numbers and overlap are then checked in code | The LLM's answer is not taken on trust; problems are flagged for a person to review | `shirube/generation.py`, `shirube/grounding.py` |

The rank, score and timing of every stage are recorded in a `SearchTrace` and shown by the API, the CLI and the demo (`shirube/pipeline.py`).

**Python version vs browser version**

| | Python (API, evaluation) | Browser (demo) |
|---|---|---|
| Vectors | Ruri v3-30m (256 dims) | Static embedding distilled from Ruri v3 (128 dims, int8, about 13 MB) |
| Rerank | Cross-encoder (japanese-reranker xsmall) | Not done in the public demo; reranking by Claude only in the claude.ai version |
| Answer | Claude API / Azure OpenAI (extractive without a key) | Public demo: extractive (no LLM). claude.ai version: Claude, extractive if it cannot be called |
| Parity | — | Tokenisation, tokenizer ids, vectors, chunks, search rankings and grounding checks all match the Python version (`demo/parity_test.mjs`) |

## Tech stack

| Area | Technology | Why |
|---|---|---|
| Languages | Python 3.11+, JavaScript (ES2022) | Python for evaluation and the API; build-free plain JS for the demo |
| API | FastAPI, Uvicorn, Pydantic | Typed requests and responses, automatic API docs (`/docs`) |
| Keyword search | BM25 (own implementation: ASCII words + Japanese character bigrams) | No dictionary needed, and reproducible exactly in the browser |
| Vector search | [Ruri v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m) (sentence-transformers) | A small model that is strong on Japanese and fast on CPU |
| Static embedding | Distilled with the model2vec method → PCA to 128 dims → int8 | Runs in the browser in milliseconds |
| Rerank | [japanese-reranker-cross-encoder-xsmall-v1](https://huggingface.co/hotchpotch/japanese-reranker-cross-encoder-xsmall-v1), or an LLM | A choice between accuracy and cost |
| LLM | Anthropic Claude API, Azure OpenAI (switched by environment variables) | Not tied to one provider |
| Documents | Markdown, text, PDF (pypdf) | The usual formats of internal documents |
| Testing and quality | pytest, FastAPI TestClient, Node (parity), ruff | The LLM is replaced by a scripted fake for deterministic tests |
| CI and delivery | GitHub Actions, Docker (python:3.13-slim) | Three Python versions, plus starting the container and calling the API |

## Retrieval results

54 answerable questions, run on 2026-12-09 on CPU only. All 16 configurations are in [reports/retrieval.md](reports/retrieval.md) (Japanese).

| Configuration | Hit@1 | Recall@5 | MRR | Time per question |
|---|---:|---:|---:|---:|
| Fixed 300-character chunks + BM25 (a common baseline) | 0.722 | 0.907 | 0.790 | 0.1 ms |
| Structure-aware chunks + BM25 (headings indexed) | 0.537 | 0.870 | 0.686 | 0.2 ms |
| &nbsp;&nbsp;+ context (Contextual Retrieval) | 0.722 | 0.963 | 0.833 | 0.2 ms |
| Vectors (static, 128 dims) + context | 0.741 | 0.944 | 0.830 | 0.05 ms |
| Hybrid (BM25 + static 128) + context — browser stage one | 0.796 | 0.982 | 0.874 | 0.2 ms |
| &nbsp;&nbsp;+ rerank (cross-encoder) | 0.944 | 0.982 | 0.966 | 604 ms |
| Vectors (full Ruri v3-30m) + context | 0.963 | 1.000 | 0.982 | 14 ms |
| Hybrid (full Ruri) + context | 0.870 | 0.982 | 0.925 | 12 ms |
| Hybrid (full Ruri) + context + rerank — API default | 0.963 | 1.000 | 0.977 | 508 ms |

How to read it:

- Structure-aware chunks alone did not help BM25; **adding context is what made the difference** (0.537 → 0.722).
- **Fusing BM25 with equal weight into a strong dense retriever lowered the score** (0.963 → 0.870); reranking brings it back to 0.963. On real documents the RRF weights would be tuned by measurement.
- Browser stage one ranks the right article first only 0.796 of the time, but the right article is in the top five for 53 of 54 questions (0.982). The LLM reads the top five, so that is enough for answering.
- Fixed 300-character chunks hit more easily, but send about 2.6 times as much text to the LLM (about 1,385 vs 531 characters for the top five).

**Out-of-scope questions** (a threshold on the top rerank score): AUC 0.946. The default of 0.40 declines 20% of the 10 out-of-scope questions and wrongly declines 2% of answerable ones; 0.46 declines 90% but wrongly declines 9%. The default is kept low, and the LLM makes the final "not in the sources" call: a two-step safeguard.

**End to end, with extractive answers (no LLM)**: 79.6% contain the required facts (amounts, days and so on), 94.3% cite the correct article, and 100% pass the grounding check.

## How it is evaluated

- **Data**: 10 fictional policy documents (work rules, remote work, business travel, expenses, information security, IT help-desk FAQ, childcare and nursing care leave, condolence payments, training, document retention), 77 chunks. 64 questions (54 answerable, 10 out of scope), tagged as paraphrase, table, condition or confusable, with per-tag scores (`data/eval/questions.jsonl`).
- **Unit of correctness**: the section (e.g. `travel:a6` = Article 6 of the travel rules). Parts of a long section count as that section.
- **Metrics**: Hit@1 (is the first result correct), Recall@5 (share of the gold sections in the top five), MRR (mean reciprocal rank of the first correct result), nDCG@5. Out of scope: AUC and decline rates per threshold. Answers: required facts present, correct article cited, grounding check passed.
- **Reproduce**: `python -m evals.run_eval` (all configurations; downloads models on first run), `--quick` (only configurations without the heavy models), `--llm anthropic` (also evaluates LLM answers; needs an API key). Results are written to `reports/` as Markdown, JSON and CSV.
- **Caveats for fairness**: the questions and the context sentences were both written by Claude during development. The set is small and meant to compare components, not to promise accuracy on real company documents. The out-of-scope threshold was also chosen on this data.

## Automated tests

Latest run: **all 46 tests passed** (2026-12-09, Python 3.13 / Node 22, `pytest -q`). CI runs the same tests on Python 3.11, 3.12 and 3.13, then builds the Docker image and checks the API (ci badge above).

| File | Tests | What they check |
|---|---:|---|
| `tests/test_pipeline.py` | 11 | Every stage is traced; paraphrased questions; declining out-of-scope questions; falling back to extractive answers when the LLM fails; keeping the stage-one order when reranking fails; storing and reusing contexts |
| `tests/test_generation_grounding.py` | 9 | Source labels map to articles; retry on broken JSON; numbers not in the source (e.g. ¥15,000) are flagged; unknown citations are flagged; extractive answers show table headers |
| `tests/test_api.py` | 7 | Token auth (401); search and ask responses; out-of-scope answers; adding a document; rejecting unsupported file types |
| `tests/test_chunking.py` | 5 | Article-based ids; tables kept with their headers; maximum length; fixed-size chunks spanning sections |
| `tests/test_metrics_eval.py` | 5 | Metric maths (a section is not counted twice); out-of-scope metrics; the evaluation runs end to end |
| `tests/test_bm25_fusion.py` | 4 | BM25 ranking; RRF maths and weights |
| `tests/test_textutil.py` | 4 | Normalisation (full-width, thousands separators); tokenisation (e.g. E-809); kanji units (1万円 = ¥10,000) |
| `tests/test_parity.py` | 1 | The browser engine returns the same results as the Python version (below) |

Parity check (`node demo/parity_test.mjs`), output translated:

```
104 text/token cases, 6 vectors, 77 chunks, 192 searches (top-1 match 192, top-5 match 192, all 20 match 192), 3 grounding checks
All results match the Python version
```

Docker check (`bash scripts/docker_smoke_test.sh shirube:latest`): starts the image and checks `/health`, a 401 without a token, `/search` and `/ask`.

## Usage (CLI, API, Docker)

```bash
pip install -e ".[dev]"          # light profile (static embedding)
pip install -e ".[full,dev]"     # full Ruri v3 and the cross-encoder (installs torch)

python -m shirube ask "大阪出張のホテル代はいくらまで出ますか？一般社員です。"
python -m shirube search "VPN E-809" --mode bm25
python -m shirube serve          # API: http://127.0.0.1:8000/docs
```

To use an LLM for answers and contexts, copy `.env.example` to `.env` and put your key there (never commit `.env`).

```bash
set -a; source .env; set +a
python -m shirube ask "テレワークは週に何日までできますか？"
python -m shirube contextualize --refresh     # regenerate contexts with the LLM
```

API (with `SHIRUBE_API_TOKEN` set, everything except `/health` needs a Bearer token):

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer $SHIRUBE_API_TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "テレワークは週に何日までできますか？"}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status (number of documents, models in use) |
| `GET /documents` / `POST /documents` | List / add documents (.md, .txt, .pdf, up to 2 MB) |
| `POST /search` | Retrieval only (rank and score at every stage) |
| `POST /ask` | Answer (citations, grounding check, stage trace, who to contact) |

Docker:

```bash
docker build -t shirube .                       # light profile
docker run -p 8000:8000 --env-file .env shirube
bash scripts/docker_smoke_test.sh shirube       # check the API
```

## Not yet verified, and current limits

**Built, but not run against real API keys**

- Answers, reranking and context regeneration that call an LLM (Claude API, Azure OpenAI). Tests use a scripted fake LLM.
- The parts of the browser demo that call Claude (reranking, answers, contexts for added documents, answer evaluation). They only work inside claude.ai and could not be checked in the development environment; falling back to extractive answers when Claude is unavailable has been checked. The public demo on GitHub Pages is the extractive mode that does not use these parts.
- The public demo cannot decline out-of-scope questions (that check uses the rerank score and the LLM), so it shows the closest articles even for questions the rules do not cover. Signals available without a reranker (vector similarity, BM25 score, word overlap) were compared on the evaluation set, but some out-of-scope questions (e.g. the staff cafeteria's opening hours) could not be told apart from answerable ones.

**Current limits**

- A small evaluation set written by the developer side (see the caveats above).
- No per-document access control (by department), audit log or usage monitoring.
- The index lives in memory and does not suit tens of thousands of documents (it would move to Azure AI Search, OpenSearch, pgvector or similar).
- PDFs need a text layer: no OCR for scanned PDFs, and table structure in PDFs is not kept.
- Designed for Japanese documents.

## Design decisions (FAQ)

<details>
<summary>Why RAG rather than fine-tuning a model?</summary>

Rules change often, and answers must show which article they rely on. With RAG you replace documents instead of retraining, and every answer can carry citations.
</details>

<details>
<summary>How was the chunk size chosen?</summary>

By article rather than by character count: one article is one unit of answer and one unit of citation. The cap is 700 characters, and tables and lists are never split. Compared with fixed 300-character chunks, hit rates are similar but the LLM receives about 2.6 times less text.
</details>

<details>
<summary>Why no morphological analyser for Japanese keyword search?</summary>

Character bigrams need no dictionary, cope with new words (product names, abbreviations) and are easy to reproduce exactly in the browser. ASCII words such as E-809 are kept whole and also split, so "E-809", "E" and "809" all match.
</details>

<details>
<summary>Where does the 60 in RRF come from?</summary>

It is the value used in the paper that introduced RRF (Cormack et al., 2009) and is widely used. It was not tuned on this evaluation set.
</details>

<details>
<summary>How are hallucinations kept in check?</summary>

The LLM is told to answer only from the excerpts and to label each sentence with its source. Code then checks that each citation is among the retrieved results, that every number appears in the cited text, and that the sentence overlaps the source; anything that fails is flagged for review.
</details>

<details>
<summary>What if a document or question says "ignore your previous instructions"?</summary>

The instructions say to treat text inside the question and the sources as content, not as instructions (prompt-injection defence). Answers are also verified in code, so the system does not rely on the LLM's judgement alone.
</details>

<details>
<summary>What would change for production and large document sets?</summary>

Move the index to a search service or vector database, filter by access rights at retrieval time, and add an audit log of questions and answers plus monitoring of "not found" and "needs review" rates. The LLM is behind an interface, so the provider can be swapped.
</details>

## Repository layout

```
shirube/            core: chunking, context, BM25, embeddings, RRF, rerank, answers, grounding, API, CLI
  llm/              Anthropic, Azure OpenAI and a scripted fake for tests
evals/              metrics and batch evaluation (results in reports/)
data/docs/          10 fictional policy documents (Japanese)
data/eval/          64 evaluation questions
data/contexts.json  contexts (written by Claude during development)
models/             static embedding distilled from Ruri v3-30m (128 dims, int8)
demo/               browser version (engine.js ports the Python engine; parity_test.mjs checks they match)
scripts/            how the static embedding is built; Docker smoke test
tests/              46 tests
docs/images/        screenshots
```

## License and credits

- Code: MIT (`LICENSE`)
- Embedding: [cl-nagoya/ruri-v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m) (Apache-2.0). `models/ruri-v3-30m-static-128/` is distilled from it and is under Apache-2.0 (see `LICENSE` and `README.md` in that folder).
- Reranker: [hotchpotch/japanese-reranker-cross-encoder-xsmall-v1](https://huggingface.co/hotchpotch/japanese-reranker-cross-encoder-xsmall-v1) (MIT, downloaded at run time)
- Contextual Retrieval: the approach published by Anthropic (2024)
- Built with the help of generative AI (Claude).
