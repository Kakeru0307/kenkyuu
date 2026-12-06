"""Jamendo-FMA captions × autotagging_genre → DeepL JA → music_axes_genre_ja.jsonl

手順:
  1. HuggingFace disco-eth/jamendo-fma-captions をストリーミングで取得
  2. autotagging_genre.tsv（手元）と track_id で突合
  3. TAG_TO_AXIS でスコア化（0/1 マルチラベル）
  4. 軸ごとに最大 TARGET_PER_AXIS 件（正例のみ）をバランス選出
  5. DeepL EN→JA
  6. JSONL 出力: {"text": JA, "scores": {axis: 0/1, ...}, "source": "jamendo_genre"}

キー: data_local/deepl_api_key.txt
出力: data/condition_encoder/music_axes_genre_ja.jsonl
"""
from __future__ import annotations

import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent.parent  # 研究/
sys.path.insert(0, str(ROOT))

DEFAULT_RAW = REPO / "data_local" / "condition_encoder_raw"
DEFAULT_KEY = REPO / "data_local" / "deepl_api_key.txt"
DEFAULT_OUT = ROOT / "data" / "condition_encoder" / "music_axes_genre_ja.jsonl"
TARGET_PER_AXIS = 500
BATCH_SIZE = 50
SLEEP_SEC = 1.0


def _read_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"DeepL key が空: {path}")
    return key


def _track_id_from_jamendo(raw: str) -> str:
    s = str(raw).strip()
    if s.startswith("track_"):
        s = s[len("track_"):]
    return s.lstrip("0") or "0"


def _load_tsv_scores(tsv: Path, existing: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """TSV を読んで track_id → scores を追加・マージ。"""
    from data.music_condition.axis_tag_map import tags_to_scores, MUSIC_AXES
    result = dict(existing)
    for line in tsv.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("TRACK_ID"):
            continue
        parts = line.split("\t")
        if len(parts) < 1:
            continue
        tid = _track_id_from_jamendo(parts[0])
        raw_tags = [t.split("---")[-1].lower() for t in parts[5:] if "---" in t]
        new_scores = tags_to_scores(raw_tags)
        if any(v > 0 for v in new_scores.values()):
            if tid in result:
                for ax in MUSIC_AXES:
                    result[tid][ax] = max(result[tid][ax], new_scores[ax])
            else:
                result[tid] = new_scores
    return result


def load_genre_map(genre_tsv: Path, moodtheme_tsv: Path | None = None) -> dict[str, dict[str, float]]:
    """genre + moodtheme TSV → track_id → scores（TAG_TO_AXIS 変換済み）。"""
    result: dict[str, dict[str, float]] = {}
    result = _load_tsv_scores(genre_tsv, result)
    print(f"[genre] {len(result)} tracks (genre)")
    if moodtheme_tsv and moodtheme_tsv.exists():
        result = _load_tsv_scores(moodtheme_tsv, result)
        print(f"[genre] {len(result)} tracks (genre+moodtheme)")
    return result


DEFAULT_PARQUET = DEFAULT_RAW / "data" / "train-00000-of-00001.parquet"


def download_captions(
    genre_map: dict[str, dict[str, float]],
    target_per_axis: int,
    parquet_path: Path = DEFAULT_PARQUET,
) -> list[dict]:
    """parquet（pandas）から jamendo-fma-captions を読み、genre_map と突合して選出。"""
    import pandas as pd
    from data.music_condition.axis_tag_map import MUSIC_AXES

    axis_counts: dict[str, int] = {a: 0 for a in MUSIC_AXES}
    selected: list[dict] = []
    seen_tids: set[str] = set()

    print(f"[parquet] 読み込み: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"[parquet] {len(df)} 行  cols={list(df.columns)}")

    # Jamendo のみ
    if "dataset" in df.columns:
        df = df[df["dataset"].str.lower() == "jamendo"]
        print(f"[parquet] Jamendo フィルタ後 {len(df)} 行")

    for _, row in df.iterrows():
        raw_id = str(row.get("id", ""))
        tid = raw_id.lstrip("0") or "0"
        if tid in seen_tids:
            continue
        scores = genre_map.get(tid)
        if scores is None:
            continue

        # chatgpt_texts は list または numpy array; 最初の要素を使う
        raw_caps = row.get("chatgpt_texts")
        if raw_caps is None:
            captions = []
        elif isinstance(raw_caps, str):
            captions = [raw_caps]
        else:
            try:
                captions = list(raw_caps)
            except Exception:
                captions = [str(raw_caps)]
        caption = captions[0].strip() if captions else ""
        if not caption:
            caption = str(row.get("salmonn_text", "")).strip()
        if not caption:
            continue

        # この行が追加できる軸があるか（TARGET 未満の軸に正例がある）
        contributes = any(
            scores.get(ax, 0) >= 1.0 and axis_counts[ax] < target_per_axis
            for ax in MUSIC_AXES
        )
        if not contributes:
            continue

        # 軸カウント更新
        for ax in MUSIC_AXES:
            if scores.get(ax, 0) >= 1.0:
                axis_counts[ax] += 1

        selected.append({"tid": tid, "caption_en": caption, "scores": scores})
        seen_tids.add(tid)

        # 全軸達成チェック
        if all(axis_counts[a] >= target_per_axis for a in MUSIC_AXES if a not in {"energy"}):
            print(f"[select] 主軸全達成: {axis_counts}")
            break

    print(f"[select] {len(selected)} 件選出 axis_counts={axis_counts}")
    return selected


def deepl_translate_batch(texts: list[str], api_key: str, free_tier: bool = True) -> list[str]:
    endpoint = (
        "https://api-free.deepl.com/v2/translate"
        if free_tier
        else "https://api.deepl.com/v2/translate"
    )
    params = urllib.parse.urlencode(
        {"text": texts, "source_lang": "EN", "target_lang": "JA"},
        doseq=True,
    ).encode()
    headers = {
        "Authorization": f"DeepL-Auth-Key {api_key}",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    req = urllib.request.Request(endpoint, data=params, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode()
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        if e.code == 403:
            raise SystemExit(f"DeepL 403 Forbidden（キー種別/エンドポイント不一致の可能性）: {body}")
        raise
    data = json.loads(body)
    return [t["text"] for t in data.get("translations", [])]


def translate_all(rows: list[dict], api_key: str, free_tier: bool, cache_path: Path) -> list[dict]:
    """EN キャプションを JA に訳してキャッシュ付きで返す。"""
    # 既存キャッシュ読み込み
    cache: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            cache[o["en"]] = o["ja"]
    print(f"[deepl] キャッシュ {len(cache)} 件")

    need = [r for r in rows if r["caption_en"] not in cache]
    print(f"[deepl] 新規翻訳 {len(need)} 件")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fc:
        for i in range(0, len(need), BATCH_SIZE):
            batch = need[i: i + BATCH_SIZE]
            texts = [r["caption_en"] for r in batch]
            ja_texts = deepl_translate_batch(texts, api_key, free_tier)
            for r, ja in zip(batch, ja_texts):
                cache[r["caption_en"]] = ja
                fc.write(json.dumps({"en": r["caption_en"], "ja": ja}, ensure_ascii=False) + "\n")
            done = min(i + BATCH_SIZE, len(need))
            print(f"[deepl] {done}/{len(need)} 訳済み")
            time.sleep(SLEEP_SEC)

    result = []
    for r in rows:
        ja = cache.get(r["caption_en"], "")
        if ja:
            result.append({**r, "caption_ja": ja})
    return result


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--genre-tsv", type=Path, default=DEFAULT_RAW / "autotagging_genre.tsv")
    ap.add_argument("--moodtheme-tsv", type=Path, default=DEFAULT_RAW / "autotagging_moodtheme.tsv")
    ap.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--key", type=Path, default=DEFAULT_KEY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target-per-axis", type=int, default=TARGET_PER_AXIS)
    ap.add_argument("--paid-tier", action="store_true", help="DeepL Pro エンドポイントを使う")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    api_key = _read_key(args.key)

    # 1. genre map (genre + moodtheme)
    genre_map = load_genre_map(args.genre_tsv, args.moodtheme_tsv)

    # 2. download & select
    selected = download_captions(genre_map, args.target_per_axis, args.parquet)

    # 3. DeepL
    cache_path = args.out.parent / "music_axes_genre_deepl_cache.jsonl"
    translated = translate_all(selected, api_key, free_tier=not args.paid_tier, cache_path=cache_path)

    # 4. 保存
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in translated:
            row = {
                "text": r["caption_ja"],
                "scores": r["scores"],
                "source": "jamendo_genre",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[done] {len(translated)} 件 → {args.out}")

    # 軸別集計
    from data.music_condition.axis_tag_map import MUSIC_AXES
    axis_pos = {a: 0 for a in MUSIC_AXES}
    for r in translated:
        for a in MUSIC_AXES:
            if r["scores"].get(a, 0) >= 1.0:
                axis_pos[a] += 1
    for a, n in axis_pos.items():
        print(f"  {a}: {n} 正例")


if __name__ == "__main__":
    main()
