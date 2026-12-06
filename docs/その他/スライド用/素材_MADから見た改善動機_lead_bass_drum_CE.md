# 素材: MAD から見た改善動機（lead / bass / drum / condition encoder）

> 別チャットで **研究進捗スライド** を起こすための根拠メモ。  
> 数値は実測のみ。lower_better（`MAD = -ln(MAUVE)`）。  
> スライド化手順は `.cursor/skills/progress-slides/SKILL.md`（タイトルは「研究進捗」のみ・% はゴール正本）。  
> **現行仕様と確定した MAD 観測だけ**を書く。

更新: 2026-12-06

---

## 0. MAD 実測（条件を揃えて比較）

| ラベル | 条件の要点 | n_ref | n_gen | MAD | 出典 |
|---|---|---|---|---|---|
| カタログ300 | 文なし・VA=(0,0)・カタログ乱択 | 2015（当時） | 300 | **≈5.49** | `mad_result_current_300.json` |
| text30_fsbs | 文あり・当時 lead・FSBS・フル尺 | **1211** | 30 | **≈2.114** | `mad_result_full_le5m_text30_fsbs.json` |
| analyze×F-seq | keep_chorder・analyze_va・F-seq | 1211 | 30 | **≈3.012** | `2026-12-05_lead_song_form_MADまとめ.md` |
| jp_condition×hand | keep_chorder・jp_condition | 1211 | 30 | **≈3.058** | `mad_result_full_le5m_text30_cond_va.json` |
| stemA_nofinger（n30） | va_retrain・F-seq・FSBSのみ | 1211 | 30 | **≈2.016** | `…_stemA_nofinger.json` |
| stemC（n30） | 同上・FingerBass 系 mix | 1211 | 30 | **≈2.499** | `…_stemC.json` |
| stemA_nofinger（n300） | 同上世代の本計測 | 1211 | 300 | **≈5.327** | `…_text300_…_stemA_nofinger.json` |
| 同 gen × ref 432 | Ambient/電子系除外後 | 432 | 300 | **≈5.345** | `2026-12-06_基準ref_左下外れ除外の結論.md` |

- **n=30 と n=300・参照集合が違う表は絶対値を直接並べない**
- 本線: 文→VA→prior→song_form→4パート→リード奏法PB

---

## 1. MAD から見た共通の動機

1. 文なしカタログでは MAD≈5.49。文条件ありでは n=30 で約2台まで下がる → **条件経路は MAD に効く**
2. 参照から Ambient/電子を除いても n300 は ≈5.33→5.35 → **生成側の分布寄せが主戦場**
3. 影響分析: ドラムの打ち込み感・ベースのルート歩きが実録音とずれる
4. SF A/B（相対）: ギター差し替えは効く。ドラム SF 単独はほぼ動かない → **ドラムは中身の条件付き学習**

---

## 2. Condition encoder（現行）

**MAD 根拠**

- 文条件ありで MAD が大きく下がる（上表）
- analyze_va×F-seq ≈3.012、jp_condition ≈3.058（文→VA 経路の差が実測である）
- ref ジャンル除外だけでは本計測が動かない → **生成に渡す genre（MUSIC_AXES 6）が必要**

**現行**

- 文 → Japanese BERT 系 → **VA(2) + genre_vec(6)**（MUSIC_AXES）
- 軸: rock / jazz / electronic / classical / energy / ballad
- 後段 lead・drum・bass の `genre_proj` と同じ 6 軸

---

## 3. リード（現行）

**MAD / 聴感根拠**

- 本線 lead は **keep_chorder**（聴感 2026-12-04 で採用）
- keep_chorder 世代 analyze×F-seq ≈3.01。stemA_nofinger n30≈2.02 / n300≈5.33
- ジャンル条件を足す必要はあるが、keep_chorder 本体は壊さない

**現行**

- `genre_proj` のみ学習（本体凍結）。`*_genre.npy` は midigas→MUSIC_AXES(6)
- `genre_dim=6`

---

## 4. ドラム（現行合意）

**MAD 根拠**

- 打ち込み感・リズム分布ギャップ（影響分析）
- ドラム SF 差し替えだけでは MAD が動かない → kit・time_feel・genre の学習

**現行**

- 入力 18ch: tonal11 + BPM1 + **time_feel4**（straight_8 / straight_16 / swing / half）+ density1 + fill1
- 学習 target: **kit24**。`generate_form` では 1 ドラムロールへ畳む
- 条件: **genre(6)** → `genre_proj`
- データ: GMD + MidiCaps（jazz/classical 全部・rock/electronic/ballad 各8000曲・強ゲート）
- 学習: ゼロから、KL anneal。パターンの幅は z（CVAE）

---

## 5. ベース（現行合意）

**MAD 根拠**

- ルート歩き偏重（影響分析）
- SF A/B でベース音色差し替えは相対改善あり。モデル側は演奏＋奏法条件

**現行**

- データ: MidiCaps prog **33–37**、品質ゲートあり
- 採用枠: **10000曲**＝fretless 7000 / slap 2000 / finger·pick 1000（7:2:1）
- 条件: **bass_cond 10**＝genre(6)+technique(4) → `genre_proj`
- 入力: tonal11 + BPM1

---

## 6. スライド並び案

| # | 見出し案 | 核 |
|---|---|---|
| 1 | 研究進捗 | 文条件で MAD は動く。n30≈2.02 / n300≈5.33。ジャンル条件を CE→4パートへ |
| 2 | MAD とは（任意） | 分布距離・1曲点ではない・lower_better |
| 3 | これまでの MAD | カタログ≈5.49 → 文条件で2台。stemA_nofinger が現行最良帯 |
| 4 | いまの基準線 | 1211×文条件。n30≈2.02 / n300≈5.33 |
| 5 | MAD が示す不足 | ジャンル不一致、drum 打ち込み、bass 単調、条件のパート未接続 |
| 6 | いまの仕様 | CE 6軸、lead genre_proj、drum kit24+feel4、bass 7:2:1+technique |
| 末尾 | 次回ゴール | `次回ミーティングゴール.md`（% は正本どおり） |

---

## 7. 一次ソース

| 種類 | パス |
|---|---|
| MAD 影響分析 | `docs/その他/MAD結果/2026-11-29_MAD4点以下に向けた影響分析.md` |
| lead×form MAD | `docs/その他/MAD結果/2026-12-05_lead_song_form_MADまとめ.md` |
| ref ジャンル除外 | `docs/その他/MAD結果/2026-12-06_基準ref_左下外れ除外の結論.md` |
| ジャンル仕様 | `docs/その他/ジャンル条件付き生成_仕様.md` |
| ゴール正本 | `docs/その他/スライド用/次回ミーティングゴール.md` |
| json | `testMad/mad_result_*.json`（上表） |

---

## 8. 一文サマリ

カタログ乱択では MAD≈5.5、文条件では n=30 で約2台まで下がる。参照のジャンル除外だけでは本計測は動かず、ドラムは音色差し替えより中身の条件学習が要る。現行は **CE の MUSIC_AXES(6)** と、**lead / drum / bass への genre 条件**で生成分布を寄せる。いまの本計測位置は n30≈2.02、n300≈5.33。
