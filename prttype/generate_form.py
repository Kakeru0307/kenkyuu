"""構成レイヤ入口: 雰囲気文 → 曲の色 → インスト構成 → 4パート連結 → 1本の MIDI。

区間ごとに進行・beat_type・奏法・bars・編成レシピを変え、ON のパートだけ生成して連結する。
リードの奏法は区間が決め、保存後にそのトラックへ pitch bend として書く。
キー・BPM は曲通し固定。編成 OFF のパートは生成スキップ。
生成後に form_manifest.json を書き、form_gate_server で評価できる。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import muspy

from generate_backing import DEFAULT_CHECKPOINT, DEFAULT_PRIOR_CHECKPOINT, generate_backing_music
from generate_bass import DEFAULT_CHECKPOINT as DEFAULT_BASS_CHECKPOINT
from generate_bass import generate_bass_music
from generate_drum import DEFAULT_CHECKPOINT as DEFAULT_DRUM_CHECKPOINT
from generate_drum import extract_kick_times, generate_drum_music
from generate_lead import DEFAULT_CHECKPOINT as _DEFAULT_LEAD_PART
from generate_lead import generate_lead_music
from inference import MIDI_DIR, deduplicate_notes, load_model
from makeData.constants import TICKS_PER_BAR
from makeData.progressions import PROGRESSION_BY_NAME
from util.midi_music_utils import crop_music_to_bars, tile_music_bars

# パッチ化下限。編成 span が短いときはこれで生成してから crop する。
_GEN_MIN_BARS = 8
# 旧 CVAE ドラム: 区間内は短いループをタイルし、区間末1小節だけ別 seed でフィル。
_DRUM_LOOP_BARS = 2
_DRUM_FILL_SEED_OFFSET = 907
from util.patch_to_midi import save_music
from util.program_utils import guitar_program_for_energy
from sample_structure_params import resolve_structure_params
from song_form import ArrSpan, SongForm, sample_song_form, section_role_to_id

SCRIPT_DIR = Path(__file__).resolve().parent
# 音並びは lead_cvae。長さ・大きさは lead_dur_vel（別 ckpt）。
_LEAD_DUR_VEL = (
    SCRIPT_DIR.parents[1]
    / "data_local"
    / "checkpoints"
    / "lead_dur_vel"
    / "lead_dur_vel_cvae_last.pt"
)
DEFAULT_LEAD_CHECKPOINT = _DEFAULT_LEAD_PART
DEFAULT_LEAD_DUR_VEL_CHECKPOINT = _LEAD_DUR_VEL if _LEAD_DUR_VEL.is_file() else None


def _shift_and_merge(
    base: muspy.Music | None,
    section: muspy.Music,
    *,
    tick_offset: int,
) -> muspy.Music:
    """section のノート時刻をずらして base に追記する。"""
    shifted_tracks: list[muspy.Track] = []
    for track in section.tracks:
        new_track = muspy.Track(
            program=track.program,
            is_drum=track.is_drum,
            name=track.name or "Backing",
        )
        for note in track.notes:
            new_track.append(
                muspy.Note(
                    time=int(note.time) + tick_offset,
                    duration=int(note.duration),
                    pitch=int(note.pitch),
                    velocity=int(note.velocity),
                )
            )
        shifted_tracks.append(new_track)

    if base is None:
        return muspy.Music(
            resolution=section.resolution,
            tempos=list(section.tempos) if section.tempos else [],
            tracks=shifted_tracks,
        )

    by_key: dict[tuple[int, str, bool], muspy.Track] = {}
    for track in base.tracks:
        key = (int(track.program), track.name or "", bool(track.is_drum))
        by_key[key] = track
    for track in shifted_tracks:
        key = (int(track.program), track.name or "", bool(track.is_drum))
        if key not in by_key:
            by_key[key] = muspy.Track(
                program=track.program,
                is_drum=track.is_drum,
                name=track.name,
            )
            base.tracks.append(by_key[key])
        by_key[key].extend(track.notes)
    return base


def _resolve_home_mode(progression: str, mode: str | None) -> str:
    if mode:
        return mode
    spec = PROGRESSION_BY_NAME.get(progression)
    if spec is None:
        raise ValueError(f"unknown progression: {progression!r}")
    return spec.mode


def _write_form_manifest(
    path: Path,
    *,
    midi_name: str,
    text: str | None,
    home_progression: str,
    home_mode: str,
    key: str,
    bpm: float,
    va: tuple[float, float],
    form: SongForm,
    lead_seed_base: int | None = None,
    guitar_program: int | None = None,
    energy: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "id": path.stem,
        "midi": midi_name,
        "text": text,
        "home_progression": home_progression,
        "home_mode": home_mode,
        "key": key,
        "bpm": float(bpm),
        "va": [float(va[0]), float(va[1])],
        "energy": energy,
        "guitar_program": guitar_program,
        "template_id": form.template_id,
        "lead_seed_base": lead_seed_base,
        "sections": [
            {
                "role": s.role,
                "label": s.label,
                "progression": s.progression,
                "bars": s.bars,
                "beat_type": s.beat_type,
                "stroke_groove": s.stroke_groove,
                "technique_type": s.technique_type,
                "energy": s.energy,
                "song_energy": s.song_energy,
                "effective_energy": s.effective_energy,
                "arrangement_id": s.arrangement_id,
            }
            for s in form.sections
        ],
        "gate": {"status": "pending", "score_fit": None, "note": ""},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _apply_lead_note_techs(
    midi_path: Path,
    *,
    seed: int | None,
) -> None:
    """Lead にノート単位奏法付与のみ（強さの上書きはしない）。"""
    from guitar_tech.apply_midi import apply_techniques_to_midi
    from guitar_tech.params import NONE_BIAS

    ckpt = SCRIPT_DIR / "checkpoints" / "guitar_tech" / "guitar_tech_apply_last.pt"
    if not ckpt.is_file():
        return
    apply_techniques_to_midi(
        midi_path,
        checkpoint=ckpt,
        out_path=midi_path,
        seed=seed,
        none_bias=NONE_BIAS,  # slide/rare は params で相対補正
        # 全ノート対象。同時発音の PB 系は eligibility が normal に落とす
        top_voice=False,
        role="lead",
        instrument_name="Lead",
    )


def generate_form(
    *,
    progression: str,
    key: str,
    bpm: float,
    bars_per_chord: int = 1,
    form: SongForm | None = None,
    home_mode: str | None = None,
    text: str | None = None,
    va: tuple[float, float] = (0.0, 0.0),
    checkpoint: Path = DEFAULT_CHECKPOINT,
    lead_checkpoint: Path = DEFAULT_LEAD_CHECKPOINT,
    lead_dur_vel_checkpoint: Path | None = DEFAULT_LEAD_DUR_VEL_CHECKPOINT,
    bass_checkpoint: Path = DEFAULT_BASS_CHECKPOINT,
    drum_checkpoint: Path = DEFAULT_DRUM_CHECKPOINT,
    output: Path | None = None,
    guitar_program: int | None = None,
    seed: int | None = None,
    temperature: float = 1.0,
    onset_segment_ticks: int = 0,
    with_lead: bool = True,
    lead_temperature: float | None = None,
    models: dict | None = None,
    music_scores: dict[str, float] | None = None,
) -> Path:
    """構成テンプレに沿って 4 パートを連結し、1本の MIDI と form_manifest を保存する。

    models: バッチ用。{'device','backing','lead','lead_dur_vel','drum','bass'} を渡すと再ロードしない。
    学習済み lead_dur_vel（大きさ）と奏法付与は既定で使う。
    music_scores: condition encoder の MUSIC_AXES → lead.sample(genre=...)。
    グリッド寄せ・power 遮蔽などのヒューリスティック後方補正は入れない。
    """
    bass_ckpt = Path(bass_checkpoint)
    drum_ckpt = Path(drum_checkpoint)
    if not bass_ckpt.is_file():
        raise FileNotFoundError(f"bass checkpoint がありません: {bass_ckpt}")
    if not drum_ckpt.is_file():
        raise FileNotFoundError(f"drum checkpoint がありません: {drum_ckpt}")

    resolved_mode = _resolve_home_mode(progression, home_mode)
    form = form or sample_song_form(
        seed=seed,
        home_progression=progression,
        home_mode=resolved_mode,
        va=va,
        bpm=float(bpm),
    )
    song_energy = form.sections[0].song_energy if form.sections else "mid"
    resolved_guitar_program = (
        int(guitar_program)
        if guitar_program is not None
        else guitar_program_for_energy(song_energy)
    )
    print(
        f"[timbre] song_energy={song_energy} guitar_program={resolved_guitar_program}",
        flush=True,
    )
    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    stem = (
        f"form_{form.template_id}_{progression}_{key}_"
        f"bpm{int(bpm):03d}_{form.total_bars}bars"
    )
    output_path = output or (MIDI_DIR / f"{stem}.mid")

    import torch

    from data.music_condition.axis_tag_map import scores_to_vec

    if models is not None:
        device = models["device"]
        backing_model = models["backing"]
        lead_model = models.get("lead") if with_lead else None
        # 履歴 text30_fsbs 系: lead はしきい値デコードのみ（dur_vel なし）
        lead_dur_vel_model = None
        drum_model = models["drum"]
        bass_model = models["bass"]
        _ = lead_dur_vel_checkpoint
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backing_model = load_model(checkpoint, device)
        lead_model = load_model(lead_checkpoint, device) if with_lead else None
        lead_dur_vel_model = None
        _ = lead_dur_vel_checkpoint  # 互換引数。本線復元まで未使用
        drum_model = load_model(drum_ckpt, device)
        bass_model = load_model(bass_ckpt, device)

    genre_vec = None
    if music_scores:
        genre_vec = torch.tensor(scores_to_vec(music_scores), dtype=torch.float32)
        top = sorted(music_scores.items(), key=lambda kv: -float(kv[1]))[:3]
        print(
            f"[genre] axes={ {k: round(float(v), 2) for k, v in top} }",
            flush=True,
        )

    music: muspy.Music | None = None
    bar_offset = 0
    section_notes: list[tuple[str, str, str, str, int, int, int, int, int]] = []
    has_lead_notes = False

    # 同じ role（Aメロ同士など）は同じ seed。出現順 i では分けない。
    lead_seed_base = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
    print(
        f"[lead-seed] base={lead_seed_base} "
        f"(source={'cli' if seed is not None else 'random'}; "
        f"role → base+role_id*1009+j*91)"
    )

    for i, section in enumerate(form.sections):
        role_id = section_role_to_id(section.role)
        section_seed = None if seed is None else int(seed) + role_id * 1009
        decode = section.decode_params
        prog = section.progression
        n_backing = n_lead = n_drum = n_bass = 0
        spans: tuple[ArrSpan, ...] = section.spans or (
            ArrSpan(bars=section.bars, parts=frozenset({"backing", "lead", "drum", "bass"})),
        )

        for j, span in enumerate(spans):
            span_seed = None if section_seed is None else int(section_seed) + j * 17
            tick_offset = bar_offset * TICKS_PER_BAR
            # パッチ化は 8 小節以上必須。短 span（lead_build の半区間など）は生成後に crop。
            gen_bars = max(_GEN_MIN_BARS, int(span.bars))
            # drum → backing → bass(キック) → lead。ヒューリスティックな後寄せはしない。
            drum_part: muspy.Music | None = None
            backing_part: muspy.Music | None = None

            if span.has("drum"):
                # seed 無しだと CVAE でも再現・区間差が曖昧なので lead 系と同じく渡す
                drum_seed = (
                    int(span_seed)
                    if span_seed is not None
                    else int(lead_seed_base) + role_id * 1009 + j * 17 + 401
                )
                # 区間内ループ＋区間末フィル（デコードではなく組み立て）
                last_drum_j = max(
                    (k for k, s in enumerate(spans) if s.has("drum")),
                    default=-1,
                )
                use_fill = j == last_drum_j and int(span.bars) >= 2
                body_bars = int(span.bars) - (1 if use_fill else 0)
                loop_bars = min(_DRUM_LOOP_BARS, max(1, body_bars))
                groove = generate_drum_music(
                    progression=prog,
                    key=key,
                    bars=_GEN_MIN_BARS,
                    bpm=bpm,
                    bars_per_chord=bars_per_chord,
                    checkpoint=drum_ckpt,
                    onset_th=float(decode["drum_onset_th"]),
                    beat_type=section.beat_type,
                    density=0.55,
                    fill=0.0,
                    genre=genre_vec,
                    seed=drum_seed,
                    temperature=float(temperature),
                    model=drum_model,
                    device=device,
                )
                groove = crop_music_to_bars(groove, loop_bars)
                if body_bars > 0:
                    drum_part = tile_music_bars(
                        groove,
                        body_bars,
                        loop_bars,
                        shift_and_merge=_shift_and_merge,
                    )
                else:
                    drum_part = None
                if use_fill:
                    fill = generate_drum_music(
                        progression=prog,
                        key=key,
                        bars=_GEN_MIN_BARS,
                        bpm=bpm,
                        bars_per_chord=bars_per_chord,
                        checkpoint=drum_ckpt,
                        onset_th=float(decode["drum_onset_th"]),
                        beat_type=section.beat_type,
                        density=0.85,
                        fill=1.0,
                        genre=genre_vec,
                        seed=int(drum_seed) + _DRUM_FILL_SEED_OFFSET,
                        temperature=float(temperature),
                        model=drum_model,
                        device=device,
                    )
                    fill = crop_music_to_bars(fill, 1)
                    drum_part = _shift_and_merge(
                        drum_part,
                        fill,
                        tick_offset=body_bars * TICKS_PER_BAR,
                    )
                assert drum_part is not None
                n_drum += sum(len(t.notes) for t in drum_part.tracks)
                music = _shift_and_merge(music, drum_part, tick_offset=tick_offset)

            if span.has("backing"):
                backing_part = generate_backing_music(
                    progression=prog,
                    key=key,
                    bars=gen_bars,
                    bpm=bpm,
                    bars_per_chord=bars_per_chord,
                    checkpoint=checkpoint,
                    guitar_program=resolved_guitar_program,
                    seed=span_seed,
                    temperature=temperature,
                    onset_th=float(decode["onset_th"]),
                    onset_segment_ticks=onset_segment_ticks,
                    stroke_groove=section.stroke_groove,
                    model=backing_model,
                    device=device,
                )
                if gen_bars != span.bars:
                    backing_part = crop_music_to_bars(backing_part, span.bars)
                n_backing += sum(len(t.notes) for t in backing_part.tracks)
                music = _shift_and_merge(music, backing_part, tick_offset=tick_offset)

            if span.has("bass"):
                kick_times = extract_kick_times(drum_part) if drum_part is not None else None
                bass_part = generate_bass_music(
                    progression=prog,
                    key=key,
                    bars=gen_bars,
                    bpm=bpm,
                    bars_per_chord=bars_per_chord,
                    checkpoint=bass_ckpt,
                    onset_th=float(decode["bass_onset_th"]),
                    energy=section.effective_energy,
                    kick_times=kick_times,
                    model=bass_model,
                    device=device,
                )
                if gen_bars != span.bars:
                    bass_part = crop_music_to_bars(bass_part, span.bars)
                n_bass += sum(len(t.notes) for t in bass_part.tracks)
                music = _shift_and_merge(music, bass_part, tick_offset=tick_offset)

            if with_lead and lead_model is not None and span.has("lead"):
                lead_seed = int(lead_seed_base) + role_id * 1009 + j * 91
                # 494184a / text30_fsbs: LEAD_ONSET_FIXED 表 + しきい値デコード（peak/dur_vel なし）
                resolved_lead_onset = float(decode["lead_onset_th"])
                resolved_lead_sustain = float(decode.get("lead_sustain_th", 0.68))
                lead_part = generate_lead_music(
                    progression=prog,
                    key=key,
                    bars=gen_bars,
                    bpm=bpm,
                    bars_per_chord=bars_per_chord,
                    checkpoint=lead_checkpoint,
                    guitar_program=resolved_guitar_program,
                    onset_th=resolved_lead_onset,
                    sustain_th=resolved_lead_sustain,
                    seed=lead_seed,
                    temperature=float(
                        lead_temperature if lead_temperature is not None else temperature
                    ),
                    blocked_power_onsets=frozenset(),
                    section_role=section.role,
                    lead_onset_peak=False,
                    model=lead_model,
                    dur_vel_model=None,
                    genre=genre_vec,
                    device=device,
                )
                if gen_bars != span.bars:
                    lead_part = crop_music_to_bars(lead_part, span.bars)
                n_here = sum(len(t.notes) for t in lead_part.tracks)
                n_lead += n_here
                if n_here > 0:
                    has_lead_notes = True
                music = _shift_and_merge(music, lead_part, tick_offset=tick_offset)

            bar_offset += span.bars

        section_notes.append(
            (
                section.label,
                section.progression,
                section.beat_type,
                section.arrangement_id,
                section.bars,
                n_backing,
                n_lead,
                n_drum,
                n_bass,
            )
        )

    if music is None:
        raise RuntimeError("セクションが空です")

    # 区間連結後も (time, pitch) 二重が残ることがある（export は区間内だけ）
    for track in music.tracks:
        track.notes = deduplicate_notes(list(track.notes))

    music.tempos = [muspy.Tempo(time=0, qpm=float(bpm))]

    save_music(music, output_path)
    if has_lead_notes:
        _apply_lead_note_techs(output_path, seed=seed)

    manifest_path = output_path.with_suffix(".json")
    _write_form_manifest(
        manifest_path,
        midi_name=output_path.name,
        text=text,
        home_progression=progression,
        home_mode=resolved_mode,
        key=key,
        bpm=bpm,
        va=va,
        form=form,
        lead_seed_base=lead_seed_base,
        guitar_program=resolved_guitar_program,
        energy=song_energy,
    )

    total = sum(len(t.notes) for t in music.tracks)
    print(f"[form] {form.describe()}")
    for label, prog, beat, arr, bars, n_b, n_l, n_d, n_ba in section_notes:
        print(
            f"  {label}[{prog}|{beat}|{arr}|{bars}]: "
            f"backing={n_b} lead={n_l} drum={n_d} bass={n_ba} notes"
        )
    print(f"home進行: {progression} / キー: {key} / BPM: {bpm}")
    print(f"トラック: {[t.name for t in music.tracks]}")
    print(f"総小節: {form.total_bars} / 総ノート: {total}")
    print(f"出力: {output_path}")
    print(f"manifest: {manifest_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "構成レイヤ付き 4 パート（backing/lead/drum/bass）を1本の MIDI に生成する。"
            "進行・キー・BPM は文→prior（無ければカタログ乱択）。"
            "区間ごとに進行対比（同 mode）を適用する。"
        ),
    )
    parser.add_argument("--text", type=str, default=None, help="雰囲気の文")
    parser.add_argument("--prior-checkpoint", type=Path, default=DEFAULT_PRIOR_CHECKPOINT)
    parser.add_argument("--prior-temperature", type=float, default=1.0)
    parser.add_argument("--prior-argmax", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--lead-ckpt", type=Path, default=DEFAULT_LEAD_CHECKPOINT)
    parser.add_argument(
        "--lead-dur-vel-ckpt",
        type=Path,
        default=DEFAULT_LEAD_DUR_VEL_CHECKPOINT,
        help="長さ・大きさ用 ckpt（省略時は lead_dur_vel、無ければ付けない）",
    )
    parser.add_argument("--bass-ckpt", type=Path, default=DEFAULT_BASS_CHECKPOINT)
    parser.add_argument("--drum-ckpt", type=Path, default=DEFAULT_DRUM_CHECKPOINT)
    parser.add_argument("--no-lead", action="store_true", help="リードなし（他3パートは常時）")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--guitar-program",
        type=int,
        default=None,
        help="GM program（省略時は song_energy から 25/27/29 を自動）",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--onset-segment-ticks",
        type=int,
        default=0,
        help="backing all-onset blob 分割幅。既定0=分割なし",
    )
    parser.add_argument(
        "--lead-temperature",
        type=float,
        default=None,
        help="lead CVAE temperature（省略時は --temperature）",
    )
    parser.add_argument("--list-templates", action="store_true")
    parser.add_argument(
        "--form-source",
        choices=("hand", "fseq", "flen"),
        default="hand",
        help="構成: hand=手書き / fseq=Memo並び+秒 / flen=手書き並び+Memo尺",
    )
    parser.add_argument(
        "--va-source",
        choices=("auto", "analyze", "condition"),
        default="auto",
        help="VA: analyze=旧XLM-R / condition=jp_condition / auto=ckptあればcondition",
    )
    args = parser.parse_args()

    if args.list_templates:
        from song_form import list_templates

        for tid, bars, path in list_templates():
            print(f"{tid:10s} {bars:3d}bars  {path}")
        return

    params = resolve_structure_params(
        text=args.text,
        prior_checkpoint=args.prior_checkpoint,
        seed=args.seed,
        sample=not args.prior_argmax,
        temperature=args.prior_temperature,
        va_source=args.va_source,
    )
    home_mode = _resolve_home_mode(params.progression, params.mode or None)
    print(
        f"[structure:{params.source}] progression={params.progression} "
        f"key={params.key} bpm={params.bpm} energy={params.energy} "
        f"mode={home_mode} va=({params.va[0]:+.2f},{params.va[1]:+.2f}) "
        f"bars_per_chord={params.bars_per_chord}"
    )

    form = sample_song_form(
        seed=args.seed,
        home_progression=params.progression,
        home_mode=home_mode,
        va=params.va,
        bpm=params.bpm,
        song_energy=params.energy,
        form_source=args.form_source,
    )
    print(f"[form:{args.form_source}] {form.describe()}", flush=True)
    generate_form(
        progression=params.progression,
        key=params.key,
        bpm=params.bpm,
        bars_per_chord=params.bars_per_chord,
        form=form,
        home_mode=home_mode,
        text=args.text,
        va=params.va,
        checkpoint=args.checkpoint,
        lead_checkpoint=args.lead_ckpt,
        lead_dur_vel_checkpoint=args.lead_dur_vel_ckpt,
        bass_checkpoint=args.bass_ckpt,
        drum_checkpoint=args.drum_ckpt,
        output=args.output,
        guitar_program=args.guitar_program,
        seed=args.seed,
        temperature=args.temperature,
        onset_segment_ticks=args.onset_segment_ticks,
        with_lead=not args.no_lead,
        lead_temperature=args.lead_temperature,
        music_scores=params.music_scores,
    )


if __name__ == "__main__":
    main()
