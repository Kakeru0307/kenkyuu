# MAD結果（既存 gen_embs cache）

- date: 2026-11-28 20:52
- runner: embs-only（gen cache + ref featurize）
- model: MERT-v1-330M / layer=24 / aggregation=max / batch_size=1

## データの内容
- ref: `testMad/ref/wav` → `cache/ref_embs`（2015 pt、この実行で新規作成）
- gen: `testMad/gen/gen_embs`（既存 300 pt。対応 WAV は欠落していたため embs のみ使用）
- 極性: lower_better（`-log(MAUVE)`）

## 生成結果
- MAD: **5.449580**
- n_ref_pt: 2015
- n_gen_pt: 300
- elapsed: 888.7 sec（約 14.8 min）
- json: `testMad/mad_result_local.json`（当時）

## 得られた結論
- ローカル RTX 5050 で ref pt 化〜 MAD まで通った。
- gen 側は当時 WAV 欠落のため、既存 cache のみでのスコア。現行実装の新規 300 本とは別セットとして扱う。
