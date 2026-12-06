"""music_axes_genre_ja.jsonl の scores を MUSIC_AXES(6) に正規化する。

旧軸 tempo_fast → energy へ。bgm → ballad へ。
再 DeepL は不要（text はそのまま）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT))

from data.music_condition.axis_tag_map import MUSIC_AXES  # noqa: E402

# 旧軸 → 新軸
_OLD_TO_NEW: dict[str, str | None] = {
    "rock": "rock",
    "jazz": "jazz",
    "electronic": "electronic",
    "classical": "classical",
    "tempo_fast": "energy",   # speed → energy へ吸収
    "energy": "energy",
    "bgm": "ballad",          # bgm → ballad へ吸収
    "ballad": "ballad",
}


def remap_scores(old: dict[str, float]) -> dict[str, float]:
    new: dict[str, float] = {a: 0.0 for a in MUSIC_AXES}
    for old_ax, v in old.items():
        new_ax = _OLD_TO_NEW.get(old_ax)
        if new_ax is not None and float(v) >= 0.5:
            new[new_ax] = max(new[new_ax], float(v))
    return new


def main() -> None:
    jsonl = ROOT / "data" / "condition_encoder" / "music_axes_genre_ja.jsonl"
    rows = [
        json.loads(line)
        for line in jsonl.read_text(encoding="utf-8").strip().splitlines()
        if line.strip()
    ]
    print(f"[remap] n={len(rows)} axes_before={list(rows[0].get('scores', {}).keys())}")

    remapped = []
    for row in rows:
        row["scores"] = remap_scores(row.get("scores", {}))
        row["axes"] = list(MUSIC_AXES)
        remapped.append(row)

    jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in remapped),
        encoding="utf-8",
    )
    print(f"[remap] done → {jsonl}")
    print(f"[remap] axes_after={list(MUSIC_AXES)}")

    # 軸ごとの件数を表示
    from collections import Counter
    axis_counts: Counter[str] = Counter()
    for row in remapped:
        for ax, v in row["scores"].items():
            if float(v) >= 0.5:
                axis_counts[ax] += 1
    print(f"[remap] axis_counts={dict(axis_counts)}")


if __name__ == "__main__":
    main()
