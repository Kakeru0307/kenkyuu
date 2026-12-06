"""lead_genre_map.json の scores を MUSIC_AXES(6) に正規化し、任意で genre.npy を書く。

midigas は再実行しない。既存 entry の genre 名から写像し直す。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT))

from data.music_condition.axis_tag_map import MUSIC_AXES  # noqa: E402

# label_lead_pairs_genre と同写像（scripts を package にしない）
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "label_lead_pairs_genre",
    ROOT / "scripts" / "label_lead_pairs_genre.py",
)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
genre_to_scores = _mod.genre_to_scores
genre_to_vec = _mod.genre_to_vec
save_genre_to_pairs = _mod.save_genre_to_pairs


def build_prefix_index(pairs_input: Path) -> dict[str, list[Path]]:
    """stab_{tag}_* を一括索引（全 dir を1回だけ走査）。"""
    index: dict[str, list[Path]] = {}
    if not pairs_input.is_dir():
        return index
    for d in pairs_input.iterdir():
        if not d.is_dir() or not d.name.startswith("stab_"):
            continue
        # stab_{tag}_... → tag は midigas と同じ切り方ではないので
        # label 側は startswith(f"stab_{tag}_")。index はフル名保持し後で filter。
        index.setdefault(d.name, []).append(d)
    return index


def find_dirs_for_tag(index_names: list[str], name_to_path: dict[str, Path], tag: str) -> list[Path]:
    prefix = f"stab_{tag}_"
    return [name_to_path[n] for n in index_names if n.startswith(prefix)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--map-json",
        type=Path,
        default=REPO / "data_local" / "lead_genre_map.json",
    )
    ap.add_argument(
        "--pairs-input",
        type=Path,
        default=REPO / "data_local" / "pairs" / "lead" / "input",
    )
    ap.add_argument(
        "--write-npy",
        action="store_true",
        help="pairs に *_genre.npy を書く",
    )
    args = ap.parse_args()

    data = json.loads(args.map_json.read_text(encoding="utf-8"))
    axis_hist: Counter[str] = Counter()
    zero = 0
    for tag, ent in data.items():
        genre = str(ent.get("genre", ""))
        scores = genre_to_scores(genre)
        ent["scores"] = scores
        ent["axes"] = list(MUSIC_AXES)
        hit = [a for a, v in scores.items() if v >= 0.5]
        if hit:
            for a in hit:
                axis_hist[a] += 1
        else:
            zero += 1

    args.map_json.write_text(
        json.dumps(data, ensure_ascii=False, indent=0),
        encoding="utf-8",
    )
    print(f"[remap] wrote {args.map_json} n={len(data)} axes={list(MUSIC_AXES)}")
    print(f"[remap] axis_hist={dict(axis_hist)} zero_vec={zero}")

    if not args.write_npy:
        return

    print(f"[npy] indexing {args.pairs_input} ...", flush=True)
    name_to_path = {
        d.name: d
        for d in args.pairs_input.iterdir()
        if d.is_dir() and d.name.startswith("stab_")
    }
    names = list(name_to_path.keys())
    print(f"[npy] dirs={len(names)}", flush=True)

    saved = 0
    miss = 0
    for i, (tag, ent) in enumerate(data.items()):
        vec = genre_to_vec(str(ent.get("genre", "")))
        dirs = find_dirs_for_tag(names, name_to_path, tag)
        if not dirs:
            miss += 1
            continue
        saved += save_genre_to_pairs(dirs, vec)
        if (i + 1) % 1000 == 0:
            print(f"[npy] {i+1}/{len(data)} saved_files={saved} miss={miss}", flush=True)

    print(f"[npy] done saved_files={saved} miss_tags={miss}")


if __name__ == "__main__":
    main()
