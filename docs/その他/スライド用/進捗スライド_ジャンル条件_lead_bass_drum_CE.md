# 研究進捗

> 発表・スライド作成用。1 見出し ≒ 1 スライド。

---

## スライド 1 — 研究進捗

- 文条件ありの MAD は n=30 で約2台まで下がる
- カタログ乱択の MAD は約5.5
- 参照のジャンル除外だけでは本計測は動かない
- 生成側へ MUSIC_AXES のジャンル条件を渡す
- condition encoder と lead / drum / bass の genre 条件付けを進めている
- 本線は文→VA→prior→song_form→4パート→リード奏法PB

---

## スライド 2 — これまでの MAD

- 文なしカタログ300の MAD は約 **5.49**
- 文条件 text30 履歴の MAD は約 **2.11**
- keep_chorder 世代の analyze×F-seq・n=30 は約 **3.01**
- stemA_nofinger・n=30 は約 **2.02**
- 同世代の n=300 は約 **5.33**
- 聴感で採用した keep_chorder と履歴最良 MAD は世代が違う

---

## スライド 3 — いまの基準線

- 文条件比較の主参照はフル尺系 **n_ref=1211**
- 現行最良帯は n30 約 **2.02**、n300 約 **5.33**
- keep_chorder 配線後の analyze×F-seq・n=30 は約 **3.01**
- 参照から Ambient と電子系を除いても n300 は約5.33から5.35
- 主戦場は生成分布の寄せである

---

## スライド 4 — MAD が示す不足・なぜ改善するか

- VA だけではジャンル条件が足りない。MUSIC_AXES をパートへ渡す
- ドラムは打ち込み感とリズム分布がずれる。音色差し替えだけでは MAD が動かない
- ドラムは kit・time_feel・genre の条件付き学習が必要
- ベースはルート歩きに偏る。奏法条件付きの学習が必要
- リードは keep_chorder を聴感で採用済み。本体は凍結し genre 条件だけ足す

---

## スライド 5 — Condition encoder

- 文を日本語 BERT に通し、VA 2次元と genre_vec 6次元を出す
- 軸は rock / jazz / electronic / classical / energy / ballad
- 本線は `jp_condition_last` を使う
- analyze×F-seq は約3.01、jp_condition は約3.06

---

## スライド 6 — リード

- 音並びの本線は **keep_chorder**
- 長さと大きさは **lead_dur_vel**
- genre は `genre_proj` だけ学習し、本体は凍結する
- 教師の genre は midigas から MUSIC_AXES 6 へ写す

---

## スライド 7 — ドラム

- 入力は tonal・BPM・time_feel4・density・fill の 18ch
- 学習 target は kit24
- genre 6次元を genre_proj に渡す
- データは GMD と MidiCaps。MidiCaps は jazz/classical 全部・rock/electronic/ballad 各8000曲（強ゲート）
- ヒット一覧で保存し、ゼロから KL anneal 付きで学習する

---

## スライド 8 — ベース

- MidiCaps の prog 33–37 を品質ゲートして使う
- 曲数枠は 10000。fretless 7000、slap 2000、finger·pick 1000
- bass_cond は genre 6次元と technique 4次元の計 10次元
- ノート一覧で保存し、強弱と長さの float は維持する
- 生成側への genre 配線は未完了

---

## スライド 9 — 次回ミーティングまでのゴール 1〜4

> 進捗は % のみ。完了 = 100%。

- Goal-1: MIDIへの奏法付与を、学習を通じて改善する　｜　進捗: 50%
  - ラベル付け見直し・種類/深さの学習予測・聴感で過剰奏法なしの確認

- Goal-2: リードフレーズ改善のためのデータ再生成・再学習　｜　進捗: 80%
  - keep_chorder 採用・genre_proj 学習。聴感と prttype 反映の確認が残り

- Goal-3: ベース・バッキング再学習後の生成品質確認　｜　進捗: 50%
  - bass/drum の条件付き pairs・疎保存・枠合意まで。Colab 学習と生成配線・聴感が残り

- Goal-4: ブラウザ仮再生をデモ可能な聴感に整える　｜　進捗: 60%
  - ギター/ベースSoundFontのパート分離感・音量とミュートの適正調整

---

## スライド 10 — 次回ミーティングまでのゴール 5〜8

- Goal-5: song_form・変調・ラスサビ・テンプレの聴感評価を記録する　｜　進捗: 20%
  - jpop_long等での区間盛り上げ差の検証・ラスサビ+2半音転調効果の記録

- Goal-6: MAD 再計測　｜　進捗: 70%
  - 主参照での SF／文条件／尺揃え／対照を実測。フル尺参照の取り直しと本線300再計測が残り

- Goal-7: 対象研究の生成を用意し、同一プロトコルで MAD 比較する　｜　進捗: 10%
  - 比較対象の選定・生成または公開出力の取得・本線と同じ参照／尺条件での MAD

- Goal-8: バッキングストローク多様化　｜　進捗: 10%
  - STROKE_GROOVE 実装 → pairs 再生成 → 再学習。Goal-3 の手前作業
