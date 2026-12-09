# Shirube（しるべ）— 社内規程に答えるRAG

社内規程・マニュアルを検索し、**条文を引用して**答える社内向けアシスタントです。
「それっぽく答える」だけでなく、**どの段で何が起きたか**と**回答が本当に根拠に基づいているか**を確かめられることを重視しました。

- 構造を保つチャンク分割（条文ごと・表は切らない）
- Contextual Retrieval（チャンクに文書内での位置づけと言い換えを書き足して索引へ）
- ハイブリッド検索（BM25 ＋ ベクトル、RRF で統合）
- リランク（日本語クロスエンコーダ、または LLM）と、点数による「範囲外」の判定
- 文ごとの引用つき回答と、**根拠の検証**（引用の実在・数字の一致・本文との重なり）
- 評価のしくみ（Hit@1・Recall@k・MRR・nDCG、設定を変えて一括比較）
- FastAPI（トークン認証）・CLI・Docker・CI、LLM の提供元の切り替え（Anthropic / Azure OpenAI）
- **ブラウザ版デモ**：検索エンジンを JavaScript に移植し、Python 版と同じ結果になることを自動テストで確認

> 文書は架空の会社「株式会社ミナトソフト」の社内規程（10文書）です。個人開発の作品で、設計・実装・評価には生成AI（Claude）を使っています。

## デモ

ブラウザ版（claude.ai のアーティファクト。閲覧には共有が必要）：質問すると、候補の順位が
キーワード → ベクトル → 統合 → 並べ直し と移っていく様子と、回答の根拠（朱色の「根拠」印）を確かめられます。
評価・仕組みの解説・文書とチャンク・ソースコードも同じ画面で見られます。

## しくみ

```mermaid
flowchart LR
  subgraph 索引を作る
    D[文書 .md / .txt / .pdf] --> C[構造チャンク<br/>条文ごと・表は切らない]
    C --> X[文脈を書き足す<br/>Contextual Retrieval]
    X --> B[(BM25<br/>英数字の語＋日本語2文字)]
    X --> V[(ベクトル<br/>Ruri v3)]
  end
  Q[質問] --> B
  Q --> V
  B --> F[RRFで統合]
  V --> F
  F --> R[リランク<br/>クロスエンコーダ / LLM]
  R -- 点数が低い --> N[規程に見つからない<br/>＋問い合わせ先]
  R --> G[回答<br/>上位5件だけ渡す・文ごとに引用]
  G --> K[根拠の検証<br/>引用・数字・重なり]
  K --> A[回答＋引用＋要確認の印]
```

| 段 | 何をするか | なぜ |
|---|---|---|
| 構造チャンク | Markdown の見出しの木をたどり、条文（第◯条・Q◯）ごとに分ける。表とリストの項目は切らない | 固定長で切ると表の見出しと数字が別れる。引用の単位も条文にそろう |
| 文脈 | チャンクごとに「どの規程の何条で何を定めているか」と言い換えを1〜2文、LLMで書き足す（保存して再利用） | 「申請は5営業日前まで」だけでは何の申請か分からない。社員は規程と違う言葉で聞く |
| ハイブリッド | BM25（辞書なしの日本語2文字分割）とベクトル検索で20件ずつ | BM25 は「E-809」や条番号に強く、ベクトルは言い換えに強い |
| RRF | 2つの順位を Σ 1/(60＋順位) で統合 | 点数の単位が違っても順位だけで混ぜられる |
| リランク | 候補20件を質問と組にして判定し直す。点数が低ければ「見つからない」 | 1段目は速さのため質問と文書を別々にベクトル化しており、細かい違いを落とす |
| 回答・検証 | 上位5件だけを LLM に渡し、文ごとに根拠の記号つきの JSON で答えさせる。数字・引用・重なりをプログラムで確認 | LLM の回答をそのまま信じず、問題があれば「要確認」で人が見られるように |

## 評価の結果

架空の規程10文書・質問64問（答えられる54問・範囲外10問）。判定は「節」の単位（1位が正解の条文なら Hit@1＝1）。CPU のみ。全設定は [reports/retrieval.md](reports/retrieval.md)。

| 設定 | Hit@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| 固定長300字 ＋ BM25（よくある素朴な作り） | 0.722 | 0.907 | 0.790 |
| 構造チャンク ＋ BM25（見出しも索引に） | 0.537 | 0.870 | 0.686 |
| 　＋ 文脈（Contextual Retrieval） | 0.722 | 0.963 | 0.833 |
| ベクトル（静的埋め込み128次元）＋ 文脈 | 0.741 | 0.944 | 0.830 |
| ハイブリッド（BM25＋静的128）＋ 文脈 ※ブラウザ版の1段目 | 0.796 | 0.982 | 0.874 |
| 　＋ リランク（クロスエンコーダ） | 0.944 | 0.982 | 0.966 |
| ベクトル（Ruri v3-30m 本体）＋ 文脈 | 0.963 | 1.000 | 0.982 |
| ハイブリッド（Ruri本体）＋ 文脈 ＋ リランク ※API版の既定 | 0.963 | 1.000 | 0.977 |

範囲外の判定（リランクの点数のしきい値）：AUC 0.946。既定 0.40 で範囲外の20%を断り、答えられる質問を誤って断るのは2%。0.46 にすると範囲外の90%を断れる代わりに誤りが9%に増える。既定では低めにして、最後は LLM が「抜粋に答えがない」と判断する2段構えにしている。

### 正直に書いておくこと

- **評価セットは小さく、自作**です。文脈の文（`data/contexts.json`）も開発中に Claude が作りました。評価の質問と同じ開発の流れで書いたため、「＋文脈」の改善幅は参考値です。実際の社内文書での精度を約束するものではありません。
- **固定長チャンクは有利に数えています**（正解の節と少しでも重なれば当たり）。固定長300字は当たりやすい代わりに、LLM に渡す量が約2.6倍（上位5件で約1,385字 vs 531字）になります。
- **強いベクトルモデルには、BM25 を等しく混ぜると下がりました**（Ruri本体だけ 0.963 → 等しく混ぜると 0.870）。リランクで取り戻していますが、実データでは RRF の重み付けを検討します。
- **クロスエンコーダの点数は 0.38〜0.95 に集まり**、範囲外の判定はしきい値に敏感です。しきい値はこの評価データを見て決めたので、実際の文書では調整し直しが要ります。
- **LLM（Claude）の回答の評価**は、APIキーのある環境で `python -m evals.run_eval --llm anthropic` を実行する必要があります（このリポジトリの数字は、LLMを使わない「抜粋」の回答のもの）。ブラウザ版の「Claudeの回答まで測る」では、その場で12問／64問を測れます。
- 未実装：文書ごとの閲覧権限（ユーザーの所属で出し分け）、監査ログ、画像だけのPDFの文字起こし（OCR）、大量文書向けのベクトルDB（pgvector など）への載せ替え。

## 使い方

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

API（`SHIRUBE_API_TOKEN` を設定すると `/health` 以外は Bearer トークンが必要）：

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
docker build -t shirube .                                  # 軽い構成
docker run -p 8000:8000 --env-file .env shirube
```

評価・テスト・ブラウザ版：

```bash
pytest -q                                   # 46件（ブラウザ版との一致の確認を含む）
python -m evals.run_eval                    # 全設定（初回はモデルのダウンロードあり）
python -m evals.run_eval --quick            # 重いモデルを使わない設定だけ
python demo/build.py && node demo/parity_test.mjs
```

## 構成

```
shirube/            本体
  documents.py      文書の読み込み（Markdown・テキスト・PDF）
  chunking.py       構造チャンク（比較用に固定長も）
  contextual.py     Contextual Retrieval（LLMで文脈を作り、保存して再利用）
  textutil.py       正規化・日本語の分かち書き（辞書なし）・数字の取り出し
  bm25.py / fusion.py / embeddings.py / rerank.py
  pipeline.py       検索と回答の流れ（各段の順位・点数・時間を trace に記録）
  generation.py     引用つき回答（JSON）と、LLMなしの抜粋回答
  grounding.py      根拠の検証
  llm/              Anthropic・Azure OpenAI・テスト用の偽物
  service.py / api.py / __main__.py
evals/              指標と一括評価（reports/ に結果）
data/docs/          架空の社内規程10文書
data/eval/          評価の質問64問
data/contexts.json  文脈（開発中に Claude が作成）
models/             Ruri v3-30m を蒸留した静的埋め込み（128次元・int8）
demo/               ブラウザ版（engine.js は Python 版の移植、parity_test.mjs で一致を確認）
scripts/            静的埋め込みの作り方
tests/              46件
```

## モデルとライセンス

- コード：MIT
- 埋め込み：[cl-nagoya/ruri-v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m)（Apache-2.0）。ブラウザ版は model2vec の方法で静的埋め込みに蒸留（`scripts/build_static_model.py`）
- リランク：[hotchpotch/japanese-reranker-cross-encoder-xsmall-v1](https://huggingface.co/hotchpotch/japanese-reranker-cross-encoder-xsmall-v1)（MIT）
- Contextual Retrieval の考え方：Anthropic（2024）
