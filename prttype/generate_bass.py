"""ベース MIDI を生成する。

流れ: 進行骨格 → bass_event CVAE（out=4）→ decode_bass_tensor → Bass トラック。
ルート強制・キック合わせ等の後処理はしない（学習表現をそのまま出す）。
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any, Literal

import muspy

from util.checkpoint_paths import resolve_part_checkpoint
from inference import MIDI_DIR, load_model, predict_bass_patches
from makeData.constants import BASS_PROGRAM
from util.midi_to_patch import midi_to_patches
from util.patch_to_midi import patches_to_music, save_music
from util.progression_input import build_backing_skeleton_music, get_progression
from util.program_utils import remap_tonal_program
from sample_structure_params import DEFAULT_PRIOR_CKPT, resolve_structure_params

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = resolve_part_checkpoint("bass")
DEFAULT_PRIOR_CHECKPOINT = DEFAULT_PRIOR_CKPT

EnergyLevel = Literal["low", "mid", "high"]

# GM: finger=33 pick=34 fretless=35 slap=36
_TECH_TO_PROGRAM = (33, 34, 35, 36)


def _apply_tempo(music: muspy.Music, bpm: float) -> muspy.Music:
    music.tempos = [muspy.Tempo(time=0, qpm=float(bpm))]
    return music


def _name_bass_track(music: muspy.Music, program: int) -> muspy.Music:
    for track in music.tracks:
        if not track.is_drum:
            track.name = "Bass"
            track.program = program
    return music


def resolve_bass_program(
    genre: Any | None = None,
    energy: EnergyLevel = "mid",
) -> int:
    """曲通しで使う GM bass program（区間で変えると merge が二重 Bass になる）。"""
    if energy not in ("low", "mid", "high"):
        energy = "mid"
    return int(_TECH_TO_PROGRAM[_bass_technique_index(genre, energy)])


def _bass_technique_index(genre: Any | None, energy: EnergyLevel) -> int:
    """technique one-hot: 0 finger / 1 pick / 2 fretless / 3 slap。"""
    scores: dict[str, float] = {}
    if genre is not None:
        try:
            import torch
            from data.music_condition.axis_tag_map import MUSIC_AXES

            g = (
                genre.detach().cpu().flatten().tolist()
                if isinstance(genre, torch.Tensor)
                else list(genre)
            )
            for i, name in enumerate(MUSIC_AXES):
                if i < len(g):
                    scores[str(name)] = float(g[i])
        except Exception:
            scores = {}
    rockish = float(scores.get("rock", 0.0) + scores.get("metal", 0.0))
    soft = float(scores.get("ballad", 0.0) + scores.get("classical", 0.0))
    if rockish >= 0.45 and rockish >= soft:
        return 3 if energy == "high" else 1
    if soft >= 0.4:
        return 2
    return 2


def _bass_cond_vec(genre: Any | None, technique_idx: int):
    """genre(6)+technique(4) → 10次元。"""
    import torch
    from data.music_condition.axis_tag_map import MUSIC_AXES

    g = torch.zeros(len(MUSIC_AXES), dtype=torch.float32)
    if genre is not None:
        if isinstance(genre, torch.Tensor):
            src = genre.detach().cpu().flatten().to(dtype=torch.float32)
        else:
            src = torch.tensor(list(genre), dtype=torch.float32).flatten()
        n = min(int(g.numel()), int(src.numel()))
        if n > 0:
            g[:n] = src[:n]
    tech = torch.zeros(4, dtype=torch.float32)
    tech[int(max(0, min(3, technique_idx)))] = 1.0
    return torch.cat([g, tech], dim=0)


def generate_bass_music(
    *,
    progression: str,
    key: str,
    bars: int = 8,
    bpm: float = 120.0,
    bars_per_chord: int = 1,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    bass_program: int | None = None,
    identity: bool = False,
    onset_th: float = 0.35,
    energy: EnergyLevel = "mid",
    kick_times: set[int] | frozenset[int] | None = None,  # 互換のため残す（未使用）
    genre: Any | None = None,
    model: Any | None = None,
    device: Any | None = None,
) -> muspy.Music:
    """進行からベースを生成し、muspy.Music を返す。

    bass_event（out=4）は decode_bass_tensor の正規経路。後処理なし。
    """
    del kick_times  # 明示的に未使用
    ckpt = Path(checkpoint)
    if not identity and not ckpt.is_file():
        raise FileNotFoundError(f"bass checkpoint がありません: {ckpt}")

    if energy not in ("low", "mid", "high"):
        energy = "mid"

    tech_idx = _bass_technique_index(genre, energy)
    resolved_program = int(BASS_PROGRAM if bass_program is None else bass_program)
    if bass_program is None:
        resolved_program = int(_TECH_TO_PROGRAM[tech_idx])

    spec = get_progression(progression)
    bpc = max(1, int(bars_per_chord))
    skeleton = build_backing_skeleton_music(
        progression=spec,
        key=key,
        bars=bars,
        bpm=bpm,
        bars_per_chord=bpc,
        chords_per_bar=1,
        raise_odd_loop_last=False,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_midi = Path(tmp) / "skeleton.mid"
        muspy.write_midi(tmp_midi, skeleton)
        patches = midi_to_patches(tmp_midi)
        if not patches:
            raise RuntimeError(f"パッチが 0 件です。bars={bars} を 8 以上にしてください。")

        if identity:
            output_patches = patches
        else:
            import torch

            if model is None or device is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = load_model(ckpt, device)
            bass_cond = _bass_cond_vec(genre, tech_idx)
            gd = int(getattr(model, "genre_dim", 0) or 0)
            if gd == int(bass_cond.numel()):
                genre_arg = bass_cond
            elif gd == 6:
                genre_arg = bass_cond[:6]
            else:
                genre_arg = None
            output_patches = predict_bass_patches(
                model,
                patches,
                device,
                input_mode="bass_root",  # event4: 進行→cat4 ルート骨格（学習と同形）
                onset_th=float(onset_th),
                bpm=float(bpm),
                genre=genre_arg,
            )

    music = patches_to_music(output_patches, onset_segment_ticks=0)
    music = remap_tonal_program(music, resolved_program)
    music = _name_bass_track(music, resolved_program)
    music = _apply_tempo(music, bpm)
    return music


def main() -> None:
    parser = argparse.ArgumentParser(description="ベース MIDI を生成する")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--prior-checkpoint", type=Path, default=DEFAULT_PRIOR_CHECKPOINT)
    parser.add_argument("--prior-temperature", type=float, default=1.0)
    parser.add_argument("--prior-argmax", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--bass-program", type=int, default=BASS_PROGRAM)
    parser.add_argument("--onset-th", type=float, default=0.35)
    args = parser.parse_args()

    params = resolve_structure_params(
        text=args.text,
        prior_checkpoint=args.prior_checkpoint,
        seed=args.seed,
        sample=not args.prior_argmax,
        temperature=args.prior_temperature,
    )
    print(
        f"[structure:{params.source}] progression={params.progression} "
        f"key={params.key} bpm={params.bpm} energy={params.energy} "
        f"mode={params.mode} bars_per_chord={params.bars_per_chord}"
    )

    energy: EnergyLevel = params.energy if params.energy in ("low", "mid", "high") else "mid"
    music = generate_bass_music(
        progression=params.progression,
        key=params.key,
        bars=params.bars,
        bpm=params.bpm,
        bars_per_chord=params.bars_per_chord,
        checkpoint=args.checkpoint,
        bass_program=args.bass_program,
        onset_th=args.onset_th,
        energy=energy,
    )
    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    out = args.output or (
        MIDI_DIR / f"bass_{params.progression}_{params.key}_bpm{int(params.bpm):03d}.mid"
    )
    save_music(music, out)
    print(f"ベース: {out}  notes={sum(len(t.notes) for t in music.tracks)}")


if __name__ == "__main__":
    main()
