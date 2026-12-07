"""MIDI に midigas でジャンルラベルを付与する。

出力:
  1. lead_genre_map.json  … {song_tag: {genre, scores}} （追記・再開可）
  2. pairs input 各 bar に barXXXX_genre.npy（展開済み pairs があれば）

MUSIC_AXES = ("rock","jazz","electronic","classical","energy","ballad")
midigas primary (23ジャンル) → 6次元スコアに変換。

pairs 命名対応:
  stab_{tag}_{wi} / gaps_{tag}_{wi} / gset_{tag}_{wi}
  gsvel_{vel}_{stem}_{wi}  （GuitarSet MIDI stem と照合）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent.parent  # 研究/
sys.path.insert(0, str(ROOT))

from data.music_condition.axis_tag_map import MUSIC_AXES

# midigas 23ジャンル → MUSIC_AXES（旧 bgm は ballad/jazz へ）
MIDIGAS_TO_AXIS: dict[str, str | None] = {
    "rock": "rock",
    "metal": "rock",
    "punk": "rock",
    "alternative": "rock",
    "jazz": "jazz",
    "electronic": "electronic",
    "blues": "jazz",
    "folk": "ballad",
    "new age": "ballad",
    "classical": "classical",
    "country": "ballad",
    "funk": "energy",
    "r&b": "energy",
    "gospel": "energy",
    "hip-hop": "energy",
    "reggae": "energy",
    "latin": "jazz",
    "pop": None,
    "piano pop rock": None,
    "soundtrack": None,
    "world": None,
    "anime piano": "ballad",
    "chinese piano pop": None,
}

N_AXES = len(MUSIC_AXES)
AXIS_IDX = {a: i for i, a in enumerate(MUSIC_AXES)}

_WIN_RE = re.compile(r"^(?P<body>.+)_(?P<wi>\d{2})$")
_GSVEL_RE = re.compile(r"^gsvel_(?P<vel>\d+)_(?P<stem>.+)_(?P<wi>\d{2})$")
_GUITARSET_STEM_RE = re.compile(r"^GuitarSet\s*-\s*(.+)$", re.IGNORECASE)


def genre_to_scores(genre_name: str) -> dict[str, float]:
    scores = {a: 0.0 for a in MUSIC_AXES}
    axis = MIDIGAS_TO_AXIS.get(genre_name.lower())
    if axis is not None:
        scores[axis] = 1.0
    return scores


def genre_to_vec(genre_name: str) -> np.ndarray:
    scores = genre_to_scores(genre_name)
    return np.array([scores[a] for a in MUSIC_AXES], dtype=np.float32)


def tag_from_path(midi_path: Path, midi_root: Path) -> str:
    try:
        rel = midi_path.relative_to(midi_root)
    except ValueError:
        rel = Path(midi_path.name)
    return str(rel.with_suffix("")).replace("\\", "_").replace("/", "_")[:80]


def lookup_keys_for_midi(tag: str, midi_path: Path | None = None) -> list[str]:
    """MIDI tag → pairs 索引キー候補（stab/gaps の tag、gsvel の stem など）。"""
    keys: list[str] = [tag]
    stem = midi_path.stem if midi_path is not None else tag
    for text in (tag, stem):
        m = _GUITARSET_STEM_RE.match(text)
        if m:
            keys.append(m.group(1).strip())
    out: list[str] = []
    seen: set[str] = set()
    for k in keys:
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def build_pairs_index(pairs_input_dir: Path) -> dict[str, list[Path]]:
    """song dir を1回走査して tag/stem → dirs の索引を作る。"""
    index: dict[str, list[Path]] = {}
    if not pairs_input_dir.is_dir():
        return index
    n = 0
    for d in pairs_input_dir.iterdir():
        if not d.is_dir():
            continue
        n += 1
        name = d.name
        keys: list[str] = []
        m = _GSVEL_RE.match(name)
        if m:
            keys.append(m.group("stem"))
        else:
            for pref in ("stab_", "gaps_", "gset_"):
                if name.startswith(pref):
                    m2 = _WIN_RE.match(name[len(pref) :])
                    if m2:
                        keys.append(m2.group("body"))
                    break
        for k in keys:
            index.setdefault(k, []).append(d)
        if n % 50000 == 0:
            print(f"[index] scanned {n} ...", flush=True)
    print(f"[index] song_dirs={n} keys={len(index)}", flush=True)
    return index


def find_song_dirs(
    pairs_input_dir: Path,
    tag: str,
    *,
    index: dict[str, list[Path]] | None = None,
    midi_path: Path | None = None,
) -> list[Path]:
    if index is not None:
        seen: set[Path] = set()
        out: list[Path] = []
        for key in lookup_keys_for_midi(tag, midi_path):
            for d in index.get(key, []):
                if d not in seen:
                    seen.add(d)
                    out.append(d)
        return out
    if not pairs_input_dir.is_dir():
        return []
    prefix = f"stab_{tag}_"
    return [
        d for d in pairs_input_dir.iterdir()
        if d.is_dir() and d.name.startswith(prefix)
    ]


def save_genre_to_pairs(song_dirs: list[Path], genre_vec: np.ndarray) -> int:
    saved = 0
    for song_dir in song_dirs:
        for tonal_npy in song_dir.glob("*_tonal.npy"):
            genre_path = tonal_npy.with_name(
                tonal_npy.name.replace("_tonal.npy", "_genre.npy")
            )
            np.save(genre_path, genre_vec)
            saved += 1
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--midi-dir",
        type=Path,
        default=REPO / "colab_train" / "lead_data" / "_keep_midi",
    )
    ap.add_argument(
        "--pairs-input",
        type=Path,
        default=REPO / "data_local" / "pairs" / "lead" / "input",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "data_local" / "lead_genre_map.json",
    )
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--skip-pairs-npy", action="store_true",
                    help="genre.npy を pairs に書かず JSON のみ")
    args = ap.parse_args()

    import midigas
    from midigas.midigas import midi_to_tokens
    from huggingface_hub import hf_hub_download

    if args.ckpt is None:
        ckpt_path = hf_hub_download(
            repo_id="projectlosangeles/midigas",
            filename="midigas_primary_genres_trained_model_3.04_epochs_65128_steps_0.2731_loss_0.9172_acc.pth",
            repo_type="model",
        )
    else:
        ckpt_path = str(args.ckpt)

    model = midigas.load_model(ckpt_path, num_classes=23, device=args.device)
    id2genre = midigas.id_to_primary_genre
    print(f"[midigas] model loaded  device={args.device}", flush=True)

    midi_files = sorted(args.midi_dir.glob("*.mid")) + sorted(args.midi_dir.glob("*.midi"))
    if args.max_files:
        midi_files = midi_files[: args.max_files]
    print(f"[midigas] MIDI {len(midi_files)} 件を処理  midi_dir={args.midi_dir}", flush=True)

    pairs_index: dict[str, list[Path]] | None = None
    if not args.skip_pairs_npy:
        print("[index] building pairs lookup ...", flush=True)
        pairs_index = build_pairs_index(args.pairs_input)

    genre_map: dict[str, dict] = {}
    if args.out_json.exists():
        try:
            genre_map = json.loads(args.out_json.read_text(encoding="utf-8"))
            print(f"[midigas] 既存 map {len(genre_map)} 件を読み込み（再開可）", flush=True)
        except Exception:
            genre_map = {}

    total_saved = 0
    skipped_tokens = 0
    skipped_pairs = 0
    genre_hist: Counter[str] = Counter()

    for i, midi_path in enumerate(midi_files):
        tag = tag_from_path(midi_path, args.midi_dir)
        # 再開: 既に JSON にある場合は skip（npy だけ書きたいときは --skip-pairs-npy なしで再実行）
        if tag in genre_map and args.skip_pairs_npy:
            continue

        if tag not in genre_map:
            try:
                seqs = midi_to_tokens(str(midi_path))
            except Exception:
                skipped_tokens += 1
                continue
            if not seqs:
                skipped_tokens += 1
                continue
            try:
                preds, probs, _ = midigas.predict(
                    model, seqs, device=args.device, batch_size=args.batch_size
                )
            except Exception:
                skipped_tokens += 1
                continue

            votes = Counter(preds)
            top_id = votes.most_common(1)[0][0]
            genre_name = id2genre[top_id]
            conf = float(
                sum(p for pd, p in zip(preds, probs) if pd == top_id)
                / max(votes[top_id], 1)
            )
            scores = genre_to_scores(genre_name)
            genre_map[tag] = {
                "genre": genre_name,
                "conf": conf,
                "scores": scores,
                "midi": midi_path.name,
            }
            genre_hist[genre_name] += 1
        else:
            genre_name = genre_map[tag]["genre"]
            scores = genre_map[tag]["scores"]

        genre_vec = np.array([float(scores.get(a, 0.0)) for a in MUSIC_AXES], dtype=np.float32)

        if not args.skip_pairs_npy:
            song_dirs = find_song_dirs(
                args.pairs_input,
                tag,
                index=pairs_index,
                midi_path=midi_path,
            )
            if not song_dirs:
                skipped_pairs += 1
            else:
                total_saved += save_genre_to_pairs(song_dirs, genre_vec)

        if (i + 1) % 200 == 0 or i == 0:
            # 途中保存
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(genre_map, ensure_ascii=False, indent=0),
                encoding="utf-8",
            )
            print(
                f"[{i+1}/{len(midi_files)}] {midi_path.name[:50]} → {genre_name}  "
                f"map={len(genre_map)} npy={total_saved} "
                f"skip_tok={skipped_tokens} skip_pairs={skipped_pairs}",
                flush=True,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(genre_map, ensure_ascii=False, indent=0),
        encoding="utf-8",
    )
    print(
        f"\n[done] map={len(genre_map)} → {args.out_json}\n"
        f"  genre.npy 保存={total_saved}  skip_tok={skipped_tokens}  skip_pairs={skipped_pairs}"
    )
    print("[genre hist]", dict(genre_hist.most_common(15)))


if __name__ == "__main__":
    main()
