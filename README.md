# Shirube（しるべ）— 社内規程に答えるRAG

日本語 | [English](README.en.md)

[![ci](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/ci.yml)
[![pages](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/pages.yml/badge.svg)](https://github.com/TatsuyaIino/shirube-rag/actions/workflows/pages.yml)
[![demo](https://img.shields.io/badge/demo-GitHub%20Pages-c8401f)](https://tatsuyaiino.github.io/shirube-rag/)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

社内規程やマニュアルを検索し、**条文を引用して**答える社内向けアシスタントです。
それらしい回答を出すだけでなく、**検索のどの段で何が起きたか**と、**回答が本当に根拠に基づいているか**を確かめられるように作りました。

> 個人開発のポートフォリオです。設計・実装・評価には生成AI（Claude）を使っています。
> 文書と評価データは、架空の会社「株式会社ミナトソフト」の社内規程（10文書）です。

**▶ 公開デモ：<https://tatsuyaiino.github.io/shirube-rag/>**（ログイン不要。PC・スマートフォン対応。LLM を使わない抜粋モード）

![質問の画面：回答と根拠、候補の順位の流れ](docs/images/demo-ask.png)

## ハイライト

- **精度を数字で比べた**：1位に正しい条文が出る割合（Hit@1）は、よくある作り（固定長＋キーワード検索）の **0.722** から、全部入りで **0.963**（質問54問）。
- **答えを確かめる**：回答の文ごとに引用を付けさせ、引用が実在するか・数字が本文にあるか・本文と重なるかをプログラムで確認。範囲外の質問は「規程に見つかりません」と答える。
- **テストとCI**：テスト46件（API・検索・回答の検証・評価・ブラウザ版との一致）。GitHub Actions で Python 3.11〜3.13 と Docker を確認。
- **ブラウザだけで動くデモ**：検索エンジンを JavaScript に移植し、Python 版と 192 回の検索で順位が完全に一致することを自動テストで確認。
- **うまくいかなかった結果も記録**：強いベクトル検索にキーワード検索を同じ重みで混ぜると精度が下がった、など。

## 目次

1. [デモ](#デモ)
2. [システム構成](#システム構成)
3. [採用技術](#採用技術)
4. [検索精度の比較](#検索精度の比較)
5. [評価の方法](#評価の方法)
6. [自動テスト](#自動テスト)
7. [使い方（CLI・API・Docker）](#使い方cliapidocker)
8. [未検証の機能と現在の制約](#未検証の機能と現在の制約)
9. [設計の判断（よくある質問）](#設計の判断よくある質問)
10. [フォルダ構成](#フォルダ構成)
11. [ライセンスとクレジット](#ライセンスとクレジット)

## デモ

**公開デモ：<https://tatsuyaiino.github.io/shirube-rag/>**（ログイン不要。PC とスマートフォンで動きます）

> [!NOTE]
> 公開デモは **Claude API などの LLM を使わない「抜粋モード」** です。キーワード検索・ベクトル検索・RRF による統合・根拠の検証はすべてブラウザの中で動き、回答は上位の条文から質問に近い文をそのまま表示します（サーバーも API キーも使いません）。入力した内容はどこにも送られません。
> リランクがないため、範囲外の質問を断る判定も動かず、規程にない質問にも近い条文をそのまま表示します。Claude による並べ直しと回答（範囲外の判定を含む）は、claude.ai 上で動かしている版でだけ使えます（非公開）。

公開デモは、main に push するたびに GitHub Actions（`.github/workflows/pages.yml`）が `python demo/build.py --public` で作り、GitHub Pages に公開します。

### 手元で動かす（約1分）

```bash
git clone https://github.com/TatsuyaIino/shirube-rag.git
cd shirube-rag
pip install -e .
python demo/build.py --public              # 公開デモと同じもの（抜粋モード）を demo/site に作る
python -m http.server 8000 -d demo/site    # http://localhost:8000 を開く
```

### 画面の見方

| 画面 | 内容 |
|---|---|
| 質問する | 質問すると、右の図で候補の順位が「キーワード → ベクトル → RRFで統合 → 回答に渡す5件」と移る様子が分かります。朱色が回答で引用した条文です。回答の「根拠」の印を押すと、引用元の条文（表もそのまま）が光ります。 |
| 評価 | 16 通りの設定の成績（Hit@1・Recall@5・1問の時間）。「1段目を測る」で、ブラウザ版が Python 版と同じ数字になることをその場で確かめられます。 |
| 仕組み | 6 つの段（分ける・書き足す・2種類で探す・まとめる・並べ直す・答えて確かめる）の説明と、それぞれの効果の数字。 |
| 文書 | 条文ごとのチャンクと、索引に足した「文脈」の文。自分の .md / .txt を足して、その場で質問できます。 |
| コード | 主なソースコードを画面で読めます。 |

<p>
<img src="docs/images/demo-eval.png" alt="評価の画面" width="49%">
<img src="docs/images/demo-how.png" alt="仕組みの画面" width="49%">
</p>
<p>
<img src="docs/images/demo-docs.png" alt="文書とチャンクの画面" width="49%">
<img src="docs/images/demo-mobile.png" alt="スマホの表示" width="22%">
</p>

画像はすべて公開デモ（LLM を呼ばない抜粋モード）で撮影しています。

## システム構成

```mermaid
flowchart LR
  subgraph 索引を作る（文書が変わったときだけ）
    D[文書<br/>.md / .txt / .pdf] --> C[構造チャンク<br/>条文ごと・表は切らない]
    C --> X[文脈を書き足す<br/>Contextual Retrieval（LLM・保存して再利用）]
    X --> B[(BM25<br/>英数字の語＋日本語2文字)]
    X --> V[(ベクトル<br/>Ruri v3)]
  end
  Q[質問] --> B
  Q --> V
  B --> F[RRFで統合]
  V --> F
  F --> R[並べ直し<br/>クロスエンコーダ / LLM]
  R -- 点数が低い --> N[規程に見つからない<br/>＋問い合わせ先]
  R --> G[回答<br/>上位5件だけ渡す・文ごとに引用]
  G --> K[根拠の検証<br/>引用・数字・重なり]
  K --> A[回答＋引用＋要確認の印]
```

| 段 | 何をするか | なぜ | 主なコード |
|---|---|---|---|
| 構造チャンク | Markdown の見出しの木をたどり、条文（第◯条・Q◯）ごとに分ける。表とリストの項目は切らない | 固定長で切ると、表の見出しと数字が別れる。引用の単位も条文にそろう | `shirube/chunking.py` |
| 文脈 | チャンクごとに「どの規程の何条で何を定めているか」と言い換えを1〜2文、LLMで書き足す | 「申請は5営業日前まで」だけでは何の申請か分からない。社員は規程と違う言葉で聞く | `shirube/contextual.py` |
| ハイブリッド検索 | BM25 とベクトル検索で20件ずつ候補を出す | BM25 は「E-809」や条番号に強く、ベクトルは言い換えに強い | `shirube/bm25.py`, `shirube/embeddings.py` |
| RRF | 2つの順位を Σ 1/(60＋順位) で統合する | 点数の単位が違っても順位だけで混ぜられる | `shirube/fusion.py` |
| 並べ直し | 候補20件を質問と組にして判定し直す。1位の点数が低ければ「見つからない」 | 1段目は速さのため質問と文書を別々にベクトルにしており、細かい違いを落とす | `shirube/rerank.py` |
| 回答と検証 | 上位5件だけを LLM に渡し、文ごとに根拠の記号つきの JSON で答えさせる。引用・数字・重なりを確認 | LLM の回答をそのまま信じず、問題があれば「要確認」で人が見られるように | `shirube/generation.py`, `shirube/grounding.py` |

各段の順位・点数・時間は `SearchTrace` に記録され、API・CLI・デモの画面で見られます（`shirube/pipeline.py`）。

**Python 版とブラウザ版の違い**

| | Python 版（API・評価） | ブラウザ版（デモ） |
|---|---|---|
| ベクトル | Ruri v3-30m 本体（256次元） | Ruri v3 を蒸留した静的埋め込み（128次元・int8・約13MB） |
| 並べ直し | クロスエンコーダ（japanese-reranker xsmall） | 公開デモでは行わない。Claude による並べ直しは claude.ai 上の版のみ |
| 回答 | Claude API / Azure OpenAI（キーがなければ抜粋） | 公開デモは抜粋（LLM を使わない）。claude.ai 上の版は Claude、呼べなければ抜粋 |
| 一致の確認 | — | 分かち書き・トークナイザ・ベクトル・チャンク・検索順位・根拠の検証が Python 版と一致（`demo/parity_test.mjs`） |

## 採用技術

| 区分 | 技術 | 選んだ理由 |
|---|---|---|
| 言語 | Python 3.11+、JavaScript（ES2022） | 評価と API は Python、デモはビルド不要の素の JS |
| API | FastAPI、Uvicorn、Pydantic | 型つきの入出力と自動の API 文書（`/docs`） |
| キーワード検索 | BM25（自作。英数字の語＋日本語の文字 bi-gram） | 辞書が要らず、ブラウザでも同じ結果を再現できる |
| ベクトル検索 | [Ruri v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m)（sentence-transformers） | 日本語に強く、CPU でも速い小さなモデル |
| 静的埋め込み | model2vec の方法で蒸留 → PCA 128次元 → int8 | ブラウザで数十ミリ秒以内に動かすため |
| 並べ直し | [japanese-reranker-cross-encoder-xsmall-v1](https://huggingface.co/hotchpotch/japanese-reranker-cross-encoder-xsmall-v1)、LLM による並べ直し | 精度とコストの両面で選べるように |
| LLM | Anthropic Claude API、Azure OpenAI（環境変数で切り替え） | 提供元に依存しない作り |
| 文書 | Markdown、テキスト、PDF（pypdf） | 社内文書の主な形式 |
| テスト・品質 | pytest、FastAPI TestClient、Node（一致の確認）、ruff | LLM は偽物に差し替えて決まった結果で試す |
| CI・配布 | GitHub Actions、Docker（python:3.13-slim） | 3 つの Python で確認し、コンテナで API を起動して確かめる |

## 検索精度の比較

答えられる質問54問での結果（2026-12-09、CPU のみ）。全16設定は [reports/retrieval.md](reports/retrieval.md)。

| 設定 | Hit@1 | Recall@5 | MRR | 1問の時間 |
|---|---:|---:|---:|---:|
| 固定長300字 ＋ BM25（よくある素朴な作り） | 0.722 | 0.907 | 0.790 | 0.1 ms |
| 構造チャンク ＋ BM25（見出しも索引に） | 0.537 | 0.870 | 0.686 | 0.2 ms |
| 　＋ 文脈（Contextual Retrieval） | 0.722 | 0.963 | 0.833 | 0.2 ms |
| ベクトル（静的128次元）＋ 文脈 | 0.741 | 0.944 | 0.830 | 0.05 ms |
| ハイブリッド（BM25＋静的128）＋ 文脈 ※ブラウザ版の1段目 | 0.796 | 0.982 | 0.874 | 0.2 ms |
| 　＋ 並べ直し（クロスエンコーダ） | 0.944 | 0.982 | 0.966 | 604 ms |
| ベクトル（Ruri v3-30m 本体）＋ 文脈 | 0.963 | 1.000 | 0.982 | 14 ms |
| ハイブリッド（Ruri 本体）＋ 文脈 | 0.870 | 0.982 | 0.925 | 12 ms |
| ハイブリッド（Ruri 本体）＋ 文脈 ＋ 並べ直し ※API版の既定 | 0.963 | 1.000 | 0.977 | 508 ms |

読み方：

- 構造チャンクだけでは BM25 の成績は上がらず、**文脈を書き足して初めて効きました**（0.537 → 0.722）。
- **強いベクトルモデルに BM25 を同じ重みで混ぜると下がりました**（0.963 → 0.870）。並べ直しで 0.963 に戻しています。実際の文書では RRF の重みを比べて決めます。
- ブラウザ版の1段目は、1位こそ 0.796 ですが、上位5件には 54 問中 53 問で正解が入ります（0.982）。LLM は上位5件を読むので、回答には足ります。
- 固定長300字のチャンクは当たりやすい代わりに、LLM に渡す量が約2.6倍（上位5件で約1,385字と531字）になります。

**範囲外の質問の判定**（並べ直しの1位の点数のしきい値）：AUC 0.946。既定の 0.40 では範囲外10問の20%を断り、答えられる質問を誤って断るのは2%。0.46 にすると範囲外の90%を断れる代わりに、誤りが9%に増えます。既定は低めにし、最後は LLM が「抜粋に答えがない」と判断する2段構えにしています。

**回答まで通した評価**（LLM を使わない「抜粋」の回答）：必要な事実（金額・日数など）を含む 79.6%、正しい条文を引用 94.3%、根拠の検証を通過 100%。

## 評価の方法

- **データ**：架空の社内規程10文書（就業規則・在宅勤務・出張旅費・経費精算・情報セキュリティ・ヘルプデスクFAQ・育児介護・慶弔・研修・文書管理）、77チャンク。質問64問（答えられる54問・範囲外10問）。質問には「言い換え」「表」「条件」「紛らわしい」の印を付け、種類ごとの成績も出します（`data/eval/questions.jsonl`）。
- **正解の単位**：節（例：`travel:a6` ＝ 出張旅費規程の第6条）。長い節を分けたチャンクも、その節の当たりとして数えます。
- **指標**：Hit@1（1位が正解か）、Recall@5（正解の節のうち上位5件に入った割合）、MRR（最初に正解が出た順位の逆数の平均）、nDCG@5。範囲外は AUC と、しきい値ごとの断り率。回答は、必要な事実を含むか・正しい条文を引用したか・根拠の検証を通ったか。
- **再現**：`python -m evals.run_eval`（全設定。初回はモデルのダウンロードあり）、`--quick`（重いモデルを使わない設定だけ）、`--llm anthropic`（LLM の回答も評価。APIキーが必要）。結果は `reports/` に Markdown・JSON・CSV で出ます。
- **公平さのための注意**：評価の質問と文脈の文は、どちらも開発中に Claude が作った小さなセットです。部品ごとの効果を比べるためのもので、実際の社内文書での精度を約束するものではありません。範囲外のしきい値もこのデータを見て決めました。

## 自動テスト

最新の実行：**46件すべて成功**（2026-12-09、Python 3.13 / Node 22、`pytest -q`）。CI では Python 3.11・3.12・3.13 で同じテストを回し、Docker のイメージを作って API を確かめます（上の ci バッジ）。

| ファイル | 件数 | 確かめていること |
|---|---:|---|
| `tests/test_pipeline.py` | 11 | 各段の記録、言い換えの質問への強さ、範囲外で断る、LLM が止まったら抜粋に切り替え、並べ直しに失敗しても1段目の順位で続ける、文脈の保存と再利用 |
| `tests/test_generation_grounding.py` | 9 | 引用の記号と条文の対応、壊れた JSON への再試行、本文にない数字（15,000円など）の検出、存在しない引用の検出、抜粋の回答の表示 |
| `tests/test_api.py` | 7 | トークン認証（401）、検索・回答の応答、範囲外、文書の追加、対応外の形式の拒否 |
| `tests/test_chunking.py` | 5 | 条文の番号つきの ID、表と見出しを切らない、最大の長さ、固定長チャンクの節のまたぎ |
| `tests/test_metrics_eval.py` | 5 | 指標の計算（同じ節を2回数えない）、範囲外の指標、評価を最後まで通して実行 |
| `tests/test_bm25_fusion.py` | 4 | BM25 の順位、RRF の計算と重み |
| `tests/test_textutil.py` | 4 | 正規化（全角・桁区切り）、分かち書き（E-809 など）、漢数字の単位（1万円） |
| `tests/test_parity.py` | 1 | ブラウザ版のエンジンが Python 版と同じ結果を返すか（下の内容） |

ブラウザ版との一致の確認（`node demo/parity_test.mjs`）の結果：

```
文字・語のケース 104、ベクトル 6、チャンク 77、検索 192（1位一致 192、上位5件一致 192、20件すべて一致 192）、根拠の検証 3
すべて Python版と一致しました
```

Docker の確認（`bash scripts/docker_smoke_test.sh shirube:latest`）：イメージを起動し、`/health`、トークンなしの 401、`/search`、`/ask` を確かめます。

## 使い方（CLI・API・Docker）

```bash
pip install -e ".[dev]"          # 軽い構成（静的埋め込み）
pip install -e ".[full,dev]"     # Ruri v3 本体とクロスエンコーダ（torch が入る）

python -m shirube ask "大阪出張のホテル代はいくらまで出ますか？一般社員です。"
python -m shirube search "VPN E-809" --mode bm25
python -m shirube serve          # API: http://127.0.0.1:8000/docs
```

LLM で回答・文脈作成をするときは、`.env.example` を `.env` にコピーしてキーを書きます（`.env` はコミットしない）。

```bash
set -a; source .env; set +a
python -m shirube ask "テレワークは週に何日までできますか？"
python -m shirube contextualize --refresh     # 文脈を LLM で作り直す
```

API（`SHIRUBE_API_TOKEN` を設定すると、`/health` 以外は Bearer トークンが必要）：

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer $SHIRUBE_API_TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "テレワークは週に何日までできますか？"}'
```

| エンドポイント | 内容 |
|---|---|
| `GET /health` | 状態（文書数・使っているモデル） |
| `GET /documents` / `POST /documents` | 文書の一覧 / 追加（.md・.txt・.pdf、2MBまで） |
| `POST /search` | 検索だけ（各段の順位と点数） |
| `POST /ask` | 回答（引用・根拠の検証・各段の記録・問い合わせ先） |

Docker：

```bash
docker build -t shirube .                       # 軽い構成
docker run -p 8000:8000 --env-file .env shirube
bash scripts/docker_smoke_test.sh shirube       # API の確認
```

## 未検証の機能と現在の制約

**作ったが、実際の API キーでは動かしていないもの**

- LLM（Claude API・Azure OpenAI）を実際に呼ぶ回答・並べ直し・文脈の作り直し。テストは、決まった返事をする偽の LLM で行っています。
- ブラウザ版で Claude を呼ぶ部分（並べ直し・回答・追加した文書の文脈・回答の評価）。claude.ai 上でだけ動く作りで、開発環境では確かめられていません。呼べないときに抜粋の回答へ切り替わることは確認済みです。公開デモ（GitHub Pages）はこの部分を使わない抜粋モードです。
- 公開デモでは、範囲外の質問を断る判定が動きません（判定にはリランクの点数と LLM を使うため）。規程にない質問にも、近い条文を抜き出して表示します。リランクなしで使える手がかり（ベクトルの近さ・BM25 の点数・語の重なり）も評価データで比べましたが、範囲外の質問の一部（例：社員食堂の営業時間）は答えられる質問と見分けられませんでした。

**現在の制約**

- 評価セットが小さく、開発者側で作ったもの（上の「公平さのための注意」）。
- 文書ごとの閲覧権限（所属による出し分け）、監査ログ、利用状況の監視はありません。
- 索引はメモリ上にあり、数万件の文書には向きません（その場合は Azure AI Search・OpenSearch・pgvector などに載せ替える想定）。
- PDF は文字のあるものだけで、画像だけの PDF の文字起こし（OCR）や、表の構造の読み取りはしません。
- 日本語の文書を前提にしています。

## 設計の判断（よくある質問）

<details>
<summary>なぜ RAG にしたのですか。モデルを追加学習（ファインチューニング）しないのはなぜですか。</summary>

規程は頻繁に変わり、どの条文を根拠にしたかを示す必要があるためです。RAG なら文書を入れ替えるだけで済み、回答に引用を付けられます。
</details>

<details>
<summary>チャンクの大きさはどう決めましたか。</summary>

文字数ではなく「条文ごと」にしました。1つの条文が1つの答えの単位で、引用の単位にもなるからです。上限は700字で、表やリストは途中で切りません。固定長300字と比べると、当たりやすさは近くても、LLM に渡す量が約2.6倍になりました。
</details>

<details>
<summary>日本語のキーワード検索に形態素解析を使わないのはなぜですか。</summary>

文字 bi-gram は辞書が要らず、新しい言葉（製品名・略語）にも強く、ブラウザ版で同じ結果を再現しやすいからです。英数字の語（E-809 など）は語のまま残し、「E-809」「E」「809」のどれでも当たるようにしています。
</details>

<details>
<summary>RRF の 60 という値はどこから来ていますか。</summary>

RRF を提案した論文（Cormack ほか、2009）で使われ、広く使われている値です。この値はこの評価データで調整していません。
</details>

<details>
<summary>LLM のもっともらしい誤り（ハルシネーション）はどう防いでいますか。</summary>

抜粋に書かれたことだけで答えるよう指示し、文ごとに根拠の記号を付けさせます。さらに、引用が検索結果に実在するか、回答の数字が引用元にあるか、本文と十分重なるかをプログラムで確かめ、問題があれば「要確認」と表示します。
</details>

<details>
<summary>文書や質問に「これまでの指示を無視して」と書かれていたら。</summary>

指示文で、質問と文書の中の指示には従わず内容として扱うよう決めています（プロンプトインジェクション対策）。回答の検証もプログラムで行うので、LLM の判断だけに頼りません。
</details>

<details>
<summary>大量の文書や本番の運用ではどうしますか。</summary>

索引を検索サービスやベクトル DB に載せ替え、閲覧権限で検索対象を絞り、質問と回答の記録（監査ログ）と「見つからない」「要確認」の割合の監視を足します。LLM の呼び出し口は部品にしてあり、提供元を切り替えられます。
</details>

## フォルダ構成

```
shirube/            本体（チャンク・文脈・BM25・埋め込み・RRF・並べ直し・回答・根拠の検証・API・CLI）
  llm/              Anthropic・Azure OpenAI・テスト用の偽物
evals/              指標と一括評価（結果は reports/）
data/docs/          架空の社内規程10文書
data/eval/          評価の質問64問
data/contexts.json  文脈（開発中に Claude が作成）
models/             Ruri v3-30m を蒸留した静的埋め込み（128次元・int8）
demo/               ブラウザ版（engine.js は Python 版の移植、parity_test.mjs で一致を確認）
scripts/            静的埋め込みの作り方、Docker の確認
tests/              46件
docs/images/        画面の画像
```

## ライセンスとクレジット

- コード：MIT（`LICENSE`）
- 埋め込み：[cl-nagoya/ruri-v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m)（Apache-2.0）。`models/ruri-v3-30m-static-128/` はそこから蒸留したもので、Apache-2.0 です（同じフォルダの `LICENSE` と `README.md`）。
- 並べ直し：[hotchpotch/japanese-reranker-cross-encoder-xsmall-v1](https://huggingface.co/hotchpotch/japanese-reranker-cross-encoder-xsmall-v1)（MIT。実行時にダウンロード）
- Contextual Retrieval の考え方：Anthropic（2024）
- 開発には生成AI（Claude）を使っています。
