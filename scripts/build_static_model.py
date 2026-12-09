"""Ruri v3（日本語の埋め込みモデル）を、ブラウザでも動く「静的埋め込み」に蒸留する。

Transformer をそのまま動かすには数十MBのモデルと推論の仕組みが要る。静的埋め込みは
「語（トークン）→ベクトル」の表を引いて平均するだけなので、ブラウザでも一瞬で計算できる。

1. model2vec の distill で各トークンのベクトルを作り、主成分分析で次元を減らす
2. 8bit（int8）に量子化して書き出す（次元ごとの倍率 scales.f32 つき）
3. 語の分け方は Ruri v3 の元のトークナイザ（SentencePiece Unigram）を使う。
   model2vec の変換後のトークナイザは Unigram を正しく再現できず1文字ずつに
   分けてしまうため（2026-12時点で確認）、元のトークナイザの語id → 表の行 の対応表
   （row_of.i32）を作って使う。
4. ブラウザ版のために、語の一覧とスコア（vocab.json）も書き出す。

使い方:
  python scripts/build_static_model.py --dims 128            # 蒸留から
  python scripts/build_static_model.py --only-mapping --out models/ruri-v3-30m-static-128
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

TEACHER = "cl-nagoya/ruri-v3-30m"


def distill_to(out: Path, dims: int) -> None:
    from model2vec.distill import distill

    t0 = time.time()
    model = distill(model_name=TEACHER, pca_dims=dims)
    print(f"distilled in {time.time() - t0:.0f}s")
    out.mkdir(parents=True, exist_ok=True)
    emb = np.asarray(model.embedding, dtype=np.float32)
    # 1次元ずつ最大の絶対値で割って int8 に（ブラウザに送る量を1/4に）
    scales = np.maximum(np.abs(emb).max(axis=0), 1e-8) / 127.0
    q = np.clip(np.round(emb / scales), -127, 127).astype(np.int8)
    q.tofile(out / "embeddings.i8")
    scales.astype(np.float32).tofile(out / "scales.f32")
    model.tokenizer.save(str(out / "distilled_tokenizer.json"))
    meta = {
        "teacher": TEACHER,
        "license": "Apache-2.0（Ruri v3）",
        "rows": int(emb.shape[0]),
        "dims": int(emb.shape[1]),
        "dtype": "int8 + per-dim scale",
        "pooling": "mean",
        "normalize": True,
        "text_normalization": "NFKC",
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def write_mapping(out: Path) -> None:
    from huggingface_hub import hf_hub_download

    orig_path = hf_hub_download(TEACHER, "tokenizer.json")
    orig = json.loads(Path(orig_path).read_text(encoding="utf-8"))
    distilled = json.loads((out / "distilled_tokenizer.json").read_text(encoding="utf-8"))
    row_by_piece: dict[str, int] = distilled["model"]["vocab"]  # BPEの形式: piece → 行
    pieces = orig["model"]["vocab"]  # Unigramの形式: [[piece, score], ...]
    row_of = np.full(len(pieces), -1, dtype=np.int32)
    for i, (piece, _score) in enumerate(pieces):
        row_of[i] = row_by_piece.get(piece, -1)
    row_of.tofile(out / "row_of.i32")
    (out / "tokenizer.json").write_text(json.dumps(orig, ensure_ascii=False), encoding="utf-8")
    # ブラウザ版のトークナイザ用（[piece, score] の配列だけ）
    (out / "vocab.json").write_text(json.dumps(pieces, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta.update({"tokenizer": "SentencePiece Unigram（Ruri v3の元のもの）", "vocab_size": len(pieces), "mapped": int((row_of >= 0).sum())})
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, default=128)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-mapping", action="store_true")
    args = ap.parse_args()
    out = Path(args.out or f"models/ruri-v3-30m-static-{args.dims}")
    if not args.only_mapping:
        distill_to(out, args.dims)
    write_mapping(out)


if __name__ == "__main__":
    main()
