# ruri-v3-30m-static-128（静的埋め込み）

[cl-nagoya/ruri-v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m)（Apache License 2.0）から作った、ブラウザでも動く軽い埋め込みです。
A lightweight static embedding derived from cl-nagoya/ruri-v3-30m (Apache License 2.0), small enough to run in a browser.

## 元のモデルからの変更 / Changes from the original model

- model2vec の方法で、語（トークン）ごとのベクトルの表に蒸留しました（文のベクトル = 語のベクトルの平均）。
  Distilled into a per-token vector table with the model2vec method (sentence vector = mean of token vectors).
- PCA で 128 次元に縮め、次元ごとの倍率つきの int8 に量子化しました（`embeddings.i8` + `scales.f32`）。
  Reduced to 128 dimensions with PCA and quantised to int8 with a per-dimension scale.
- 語の分け方は元の SentencePiece Unigram のトークナイザ（`tokenizer.json`）をそのまま使い、語の番号から表の行への対応を `row_of.i32` に置きました。
  The original SentencePiece Unigram tokenizer is kept as is; `row_of.i32` maps token ids to table rows.
- 作り方は `scripts/build_static_model.py` にあります。 / See `scripts/build_static_model.py`.

## ライセンス / License

Apache License 2.0（このフォルダの `LICENSE`）。元のモデルの著作者は cl-nagoya（名古屋大学）です。
Apache License 2.0 (see `LICENSE` in this folder). The original model is by cl-nagoya (Nagoya University).
