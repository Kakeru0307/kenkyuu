"""リードギター MIDI（単音主体＋一部パワーコード）を生成する。

構造パラメータ（進行・キー・BPM）はユーザー指定せず、学習データ分布からサンプルする。
関数引数の progression/key/bpm は内部用。
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import muspy

from util.checkpoint_paths import resolve_part_checkpoint, resolve_structure_prior_checkpoint
from inference import (
    MIDI_DIR,
    export_guitar_music,
    load_model,
    model_in_channels,
    predict_patches,
)
from util.midi_to_patch import midi_to_patches
from util.patch_to_midi import (
    patches_to_music,
    save_music,
)
from util.progression_input import (
    build_backing_skeleton_music,
    get_progression,
)
from util.program_utils import (
    GUITAR_OVERDRIVE_PROGRAM,
    remap_tonal_program,
)
from makeData.progressions import resolve_progression_chords
from sample_structure_params import resolve_structure_params

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = resolve_part_checkpoint("lead")
DEFAULT_PRIOR_CHECKPOINT = resolve_structure_prior_checkpoint()
# 強弱がこの MIDI velocity 未満のノートは捨てる（弱い発音の掃除）
DEFAULT_LEAD_MIN_VELOCITY = 45


def _apply_tempo(music: muspy.Music, bpm: float) -> muspy.Music:
    music.tempos = [muspy.Tempo(time=0, qpm=float(bpm))]
    return music


def _drop_soft_lead_notes(music: muspy.Music, *, min_velocity: int) -> muspy.Music:
    """Lead トラックで min_velocity 未満のノートを除去する。"""
    th = max(1, int(min_velocity))
    for track in music.tracks:
        if track.is_drum:
            continue
        track.notes = [n for n in track.notes if int(n.velocity) >= th]
    return music


def _shape_lead_voicings(
    music: muspy.Music,
    program: int,
    *,
    allow_power_chords: bool,
    blocked_power_onsets: set[int] | frozenset[int] | None = None,
) -> muspy.Music:
    """単音を基本に、完全5度の2音だけをpower chordとして残す。"""
    blocked = blocked_power_onsets or frozenset()
    for track in music.tracks:
        if track.is_drum:
            continue
        by_time: dict[int, list[muspy.Note]] = {}
        for note in track.notes:
            by_time.setdefault(int(note.time), []).append(note)
        selected: list[muspy.Note] = []
        for time, notes in by_time.items():
            notes = sorted(notes, key=lambda n: n.pitch)
            pair: tuple[muspy.Note, muspy.Note] | None = None
            if allow_power_chords and time not in blocked:
                by_pitch = {int(n.pitch): n for n in notes}
                for root in sorted(by_pitch):
                    if root + 7 in by_pitch:
                        pair = (by_pitch[root], by_pitch[root + 7])
                        break
            if pair is not None:
                selected.extend(pair)
            else:
                selected.append(notes[-1])
        track.notes = sorted(selected, key=lambda n: (n.time, n.pitch))
        track.name = "Lead"
        track.program = program
    return music


def generate_lead_music(
    *,
    progression: str,
    key: str,
    bars: int = 8,
    bpm: float = 120.0,
    bars_per_chord: int = 1,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    guitar_program: int = GUITAR_OVERDRIVE_PROGRAM,
    identity: bool = False,
    onset_th: float = 0.50,
    sustain_th: float = 0.64,
    seed: int | None = None,
    temperature: float = 1.0,
    blocked_power_onsets: set[int] | frozenset[int] | None = None,
    section_role: str | None = None,
    lead_onset_peak: bool = False,
    min_velocity: int = 1,
    max_onsets_per_bar: int = 6,
    max_note_duration_ticks: int = 8,
    harmony_thin_level: int = 0,
    model=None,
    dur_vel_model=None,
    device=None,
    genre=None,
) -> muspy.Music:
    """進行からリードを生成し、muspy.Music を返す（ファイル保存なし）。

    既定は text30_fsbs 系: しきい値デコード + thin_lead（peak/dur_vel なし）。
    lead_onset_peak: 発音マップの山で発音（新経路）。
    min_velocity: これ未満の velocity ノートは捨てる（1 で無効）。
    genre: MUSIC_AXES(6) ベクトル（torch.Tensor / list / None）。genre_proj 付き ckpt 用。
    """
    spec = get_progression(progression)

    skeleton = build_backing_skeleton_music(
        progression=spec,
        key=key,
        bars=bars,
        bpm=bpm,
        bars_per_chord=bars_per_chord,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_midi = Path(tmp) / "skeleton.mid"
        muspy.write_midi(tmp_midi, skeleton)
        patches = midi_to_patches(tmp_midi)
        if not patches:
            raise RuntimeError(f"パッチが 0 件です。bars={bars} を 8 以上にしてください。")

        allow_power_chords = False
        if identity:
            output_patches = patches
        else:
            import torch

            if model is None or device is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = load_model(checkpoint, device)
            # power は後段 _shape_lead_voicings で処理。
            allow_power_chords = model_in_channels(model) >= 13
            genre_t = None
            if genre is not None:
                if not isinstance(genre, torch.Tensor):
                    genre_t = torch.tensor(genre, dtype=torch.float32)
                else:
                    genre_t = genre
            output_patches = predict_patches(
                model,
                patches,
                device,
                input_mode="downbeat_chord",
                guitar_only=True,
                onset_th=onset_th,
                sustain_th=sustain_th,
                seed=seed,
                temperature=float(temperature),
                bpm=float(bpm),
                blocked_power_onsets=blocked_power_onsets,
                section_role=section_role,
                lead_onset_peak=bool(lead_onset_peak),
                dur_vel_model=dur_vel_model,
                genre=genre_t,
            )

    # lead は all-onset 固定分割しない。blob は分割なしで1ノート。
    # 次ノート切断は onset/sustain 両方。絶対上限だけ旧 protect を残さない。
    music = patches_to_music(output_patches)
    music = export_guitar_music(
        remap_tonal_program(music, guitar_program),
        program=guitar_program,
        include_drums=False,
    )
    music = _shape_lead_voicings(
        music,
        guitar_program,
        allow_power_chords=allow_power_chords,
        blocked_power_onsets=blocked_power_onsets,
    )
    from util.lead_phrase import cap_lead_note_durations, thin_lead_melody

    music = thin_lead_melody(
        music,
        key=key,
        mode=str(spec.mode),
        progression=spec,
        bars=int(bars),
        bars_per_chord=int(bars_per_chord),
        max_onsets_per_bar=int(max_onsets_per_bar),
        harmony_thin_level=int(harmony_thin_level),
    )
    music = cap_lead_note_durations(music, max_duration_ticks=int(max_note_duration_ticks))
    if int(min_velocity) > 1:
        music = _drop_soft_lead_notes(music, min_velocity=int(min_velocity))
    music = _apply_tempo(music, bpm)
    return music


def generate_lead(
    *,
    progression: str,
    key: str,
    bars: int = 8,
    bpm: float = 120.0,
    bars_per_chord: int = 1,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    output: Path | None = None,
    save_skeleton: bool = False,
    guitar_program: int = GUITAR_OVERDRIVE_PROGRAM,
    identity: bool = False,
    onset_th: float = 0.50,
    sustain_th: float = 0.64,
    seed: int | None = None,
    temperature: float = 1.0,
    blocked_power_onsets: set[int] | frozenset[int] | None = None,
    apply_tech: bool = True,
    tech_checkpoint: Path | None = None,
    tech_seed: int | None = None,
    tech_none_bias: float | None = None,
) -> Path:
    """進行からリード MIDI を生成して保存する（既定で奏法付与）。"""
    spec = get_progression(progression)
    chords = resolve_progression_chords(spec, key)
    chord_label = "-".join(
        f"{root}{'' if quality == 'maj' else quality}" for root, quality in chords
    )

    stem = f"lead_{progression}_{key}_bpm{int(bpm):03d}_{bars}bars"
    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    output_path = output or (MIDI_DIR / f"{stem}.mid")
    skeleton_path = MIDI_DIR / f"{stem}_skeleton.mid"

    if save_skeleton:
        skeleton = build_backing_skeleton_music(
            progression=spec,
            key=key,
            bars=bars,
            bpm=bpm,
            bars_per_chord=bars_per_chord,
        )
        save_music(skeleton, skeleton_path)

    music = generate_lead_music(
        progression=progression,
        key=key,
        bars=bars,
        bpm=bpm,
        bars_per_chord=bars_per_chord,
        checkpoint=checkpoint,
        guitar_program=guitar_program,
        identity=identity,
        onset_th=onset_th,
        sustain_th=sustain_th,
        seed=seed,
        temperature=temperature,
        blocked_power_onsets=blocked_power_onsets,
    )
    save_music(music, output_path)
    if apply_tech:
        from guitar_tech.apply_midi import apply_techniques_overwrite
        from guitar_tech.params import NONE_BIAS

        apply_techniques_overwrite(
            output_path,
            checkpoint=tech_checkpoint,
            seed=tech_seed,
            none_bias=NONE_BIAS if tech_none_bias is None else float(tech_none_bias),
            role="lead",
            instrument_name="Lead",
        )
        print(f"奏法付与: {output_path}（素は {output_path.stem}_bare.mid）")

    note_count = sum(len(t.notes) for t in music.tracks)
    print(f"進行: {progression} ({spec.family}, mode={spec.mode})")
    print(f"キー: {key} / 例: {chord_label}")
    print(f"BPM: {bpm}, bars: {bars}, bars_per_chord: {bars_per_chord}")
    if save_skeleton:
        print(f"骨格: {skeleton_path}")
    print(f"リード: {output_path}")
    print(f"ノート数(単音主体・power chord許容): {note_count}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "リードギター MIDI（単音主体＋一部power chord）を生成する。"
            "進行・キー・BPM はユーザー指定せず、文→WRIME→prior（無ければカタログ乱択）。"
        ),
    )
    parser.add_argument("--text", type=str, default=None, help="雰囲気の文（WRIME→prior）")
    parser.add_argument("--prior-checkpoint", type=Path, default=DEFAULT_PRIOR_CHECKPOINT)
    parser.add_argument(
        "--prior-temperature",
        type=float,
        default=1.0,
        help="prior サンプリング温度",
    )
    parser.add_argument(
        "--prior-argmax",
        action="store_true",
        help="prior をサンプルせず argmax（決定的）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="prior / カタログの乱数シード。省略時は毎回違う prior サンプル",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=None)
    # 旧CLI互換。スケルトンは常に保存しない。
    parser.add_argument("--no-skeleton", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--guitar-program", type=int, default=GUITAR_OVERDRIVE_PROGRAM)
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="CVAE sample temperature（大きいほど多様）",
    )
    parser.add_argument(
        "--no-apply-tech",
        action="store_true",
        help="奏法付与をスキップ（既定は常時付与）",
    )
    parser.add_argument(
        "--tech-checkpoint",
        type=Path,
        default=None,
        help="奏法付与 ckpt（省略時: checkpoints/guitar_tech/guitar_tech_apply_last.pt）",
    )
    parser.add_argument(
        "--tech-none-bias",
        type=float,
        default=None,
        help="奏法付与: none logit バイアス（省略時: guitar_tech.params.NONE_BIAS）",
    )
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
    generate_lead(
        progression=params.progression,
        key=params.key,
        bars=params.bars,
        bpm=params.bpm,
        bars_per_chord=params.bars_per_chord,
        checkpoint=args.checkpoint,
        output=args.output,
        save_skeleton=False,
        guitar_program=args.guitar_program,
        seed=args.seed,
        temperature=args.temperature,
        apply_tech=not args.no_apply_tech,
        tech_checkpoint=args.tech_checkpoint,
        tech_seed=args.seed,
        tech_none_bias=args.tech_none_bias,
    )


if __name__ == "__main__":
    main()
