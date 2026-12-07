"""MIDI -> パッチ -> U-Net -> MIDI の推論パイプライン。"""

from __future__ import annotations

import argparse
from pathlib import Path

import muspy
import numpy as np
import torch

from util.checkpoint_paths import resolve_part_checkpoint
from util.midi_to_patch import (
    MidiPatch,
    TICKS_PER_BAR,
    constrain_guitar_from_input_onsets,
    decode_lead_onset_peak_pianoroll,
    lead_velocity_map_from_onset_confidence,
    denormalize_pianoroll_inference,
    filter_pitch_range_chw,
    midi_to_patches,
    normalize_pianoroll,
)
from model import DUR_HEAD_MAX_TICKS, CVAEUNet, FiLMCVAEUNet, build_cvae, build_unet
from util.patch_to_midi import patches_to_music, save_music
from util.skeleton import PAIR_MODES, make_input_tonal
from util.density_cond import midi_tempo_bpm
from makeData.constants import BASS_PITCH_MAX, BASS_PITCH_MIN, BASS_PROGRAM
from makeData.event_schema import (
    BASS_DELTA_CH,
    BASS_DUR_CH,
    BASS_EVENT_CHANNELS,
    BASS_ONSET_CH,
    BASS_VEL_CH,
)
from util.program_utils import (
    GUITAR_OVERDRIVE_PROGRAM,
    GUITAR_PITCH_MAX,
    GUITAR_PITCH_MIN,
    GUITAR_PROGRAM,
    guitar_track_name,
    remap_tonal_program,
)

SCRIPT_DIR = Path(__file__).resolve().parent
MIDI_DIR = SCRIPT_DIR / "midi"
GUITAR_CATEGORY = GUITAR_PROGRAM // 8
BASS_CATEGORY = BASS_PROGRAM // 8
INFERENCE_MODES = PAIR_MODES + ("full",)


def generated_midi_path(input_midi: Path) -> Path:
    """入力曲名に対応した生成 MIDI を midi/ 配下へ保存する。"""
    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    return MIDI_DIR / f"{input_midi.stem}_generated.mid"


def deduplicate_notes(notes: list[muspy.Note]) -> list[muspy.Note]:
    """スライディングウィンドウ由来の重複ノートを除去する。"""
    by_key: dict[tuple[int, int], muspy.Note] = {}
    for note in notes:
        key = (note.time, note.pitch)
        existing = by_key.get(key)
        if existing is None or note.duration > existing.duration:
            by_key[key] = note
    return sorted(by_key.values(), key=lambda note: (note.time, note.pitch))


def export_guitar_music(
    music: muspy.Music,
    *,
    program: int = GUITAR_PROGRAM,
    include_drums: bool = False,
) -> muspy.Music:
    """DAW 向けに非ドラムを 1 本のギタートラックにまとめる。"""
    tonal_notes: list[muspy.Note] = []
    drum_tracks: list[muspy.Track] = []
    for track in music.tracks:
        if track.is_drum:
            drum_tracks.append(track)
        else:
            tonal_notes.extend(track)

    guitar_track = muspy.Track(
        program=program,
        is_drum=False,
        name=guitar_track_name(program),
    )
    guitar_track.extend(deduplicate_notes(tonal_notes))

    tracks = [guitar_track]
    if include_drums:
        tracks.extend(drum_tracks)

    return muspy.Music(
        resolution=music.resolution,
        tracks=tracks,
        tempos=getattr(music, "tempos", None) or [],
    )


def _infer_in_channels(state_dict: dict) -> int | None:
    for key, weight in state_dict.items():
        if key.endswith("encoder.conv1.weight"):
            return int(weight.shape[1])
    return None


def model_in_channels(model: torch.nn.Module, default: int = 11) -> int:
    """CVAE は model.in_channels。素の smp.Unet は encoder.conv1。"""
    n = getattr(model, "in_channels", None)
    if isinstance(n, int):
        return n
    try:
        return int(model.encoder.conv1.in_channels)  # type: ignore[attr-defined]
    except Exception:
        return default


def load_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint["model_state_dict"]
    genre_dim = int(checkpoint.get("genre_dim", 0) or 0)
    if checkpoint.get("model_type") in ("cvae", "cvae_drum", "cvae_film"):
        # drum_kit 等は use_film=True 学習だが model_type が "cvae" のままのことがある。
        in_ch = int(checkpoint.get("in_channels", 11))
        latent_dim = int(checkpoint.get("latent_dim", 16))
        use_film = (
            checkpoint.get("model_type") == "cvae_film"
            or genre_dim > 0
            or any(k.startswith("genre_proj") for k in state)
        )
        if not use_film:
            w = state.get("decoder.encoder.conv1.weight")
            if w is not None and int(w.shape[1]) == in_ch:
                use_film = True
        model = build_cvae(
            in_channels=in_ch,
            out_channels=int(checkpoint.get("out_channels", 11)),
            latent_dim=latent_dim,
            use_film=use_film,
            genre_dim=genre_dim if use_film else 0,
        )
    else:
        inferred = _infer_in_channels(state)
        in_ch = int(checkpoint.get("in_channels", inferred or 11))
        out_ch = int(checkpoint.get("out_channels", 11))
        model = build_unet(in_channels=in_ch, out_channels=out_ch)
    # vel/onset/dur head 等は新規追加のため、旧 ckpt は missing になりうる
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"警告: 未使用キー {len(unexpected)} 個: {checkpoint_path.name}")
    if missing:
        print(f"警告: 欠落キー {len(missing)} 個（初期値のまま）: {checkpoint_path.name}")
    model.to(device)
    model.eval()
    role = checkpoint.get("role")
    if isinstance(role, str):
        setattr(model, "role", role)
    return model


def _append_bpm_cond(tensor: torch.Tensor, bpm: float) -> torch.Tensor:
    """(B,11,H,W) → (B,12,H,W)。"""
    from util.density_cond import bpm_to_unit

    b, _, h, w = tensor.shape
    unit = float(bpm_to_unit(bpm))
    cond = tensor.new_full((b, 1, h, w), unit)
    return torch.cat([tensor, cond], dim=1)


def _append_beat_cond(tensor: torch.Tensor, beat_type: str) -> torch.Tensor:
    """旧 12箱 beat one-hot（in=24 ckpt 互換）。現行 kit24 は _append_time_feel_cond。"""
    from makeData.drum import beat_type_to_id, make_beat_onehot_map

    b, _, h, w = tensor.shape
    beat_id = beat_type_to_id(beat_type)
    onehot = make_beat_onehot_map(beat_id, height=h, width=w)
    cond = torch.from_numpy(onehot).to(device=tensor.device, dtype=tensor.dtype)
    cond = cond.unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([tensor, cond], dim=1)


def _append_time_feel_cond(tensor: torch.Tensor, beat_type: str) -> torch.Tensor:
    """(B,12,H,W) → (B,16,H,W)。time_feel 4値 one-hot。

    song_form の旧 BEAT_TYPES 名も legacy map で 4値へ落とす。
    """
    from util.time_feel_from_midi import make_time_feel_onehot_map, time_feel_to_id

    b, _, h, w = tensor.shape
    feel_id = time_feel_to_id(beat_type)
    onehot = make_time_feel_onehot_map(feel_id, height=h, width=w)
    cond = torch.from_numpy(onehot).to(device=tensor.device, dtype=tensor.dtype)
    cond = cond.unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([tensor, cond], dim=1)


def _append_groove_cond(tensor: torch.Tensor, stroke_groove: str) -> torch.Tensor:
    """(B,12,H,W) → (B,20,H,W)。stroke/arp one-hot 8ch。"""
    from makeData.stroke_cond import groove_cond_to_id, make_groove_onehot_map

    b, _, h, w = tensor.shape
    gid = groove_cond_to_id(stroke_groove)
    onehot = make_groove_onehot_map(gid, height=h, width=w)
    cond = torch.from_numpy(onehot).to(device=tensor.device, dtype=tensor.dtype)
    cond = cond.unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([tensor, cond], dim=1)


def _append_section_cond(
    tensor: torch.Tensor,
    section_role: str | None,
) -> torch.Tensor:
    """lead 13ch → 20ch。section one-hot 7ch。role 無しは全ゼロ。"""
    from song_form import SECTION_ROLES, make_section_onehot_map, section_role_to_id

    b, _, h, w = tensor.shape
    n = len(SECTION_ROLES)
    if section_role is None:
        onehot = np.zeros((n, h, w), dtype=np.float32)
    else:
        onehot = make_section_onehot_map(
            section_role_to_id(section_role),
            height=h,
            width=w,
        )
    cond = torch.from_numpy(onehot).to(device=tensor.device, dtype=tensor.dtype)
    cond = cond.unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([tensor, cond], dim=1)


def _append_power_attack_cond(
    tensor: torch.Tensor,
    blocked_onsets: set[int] | frozenset[int] | None,
    *,
    patch_bar_index: int,
) -> torch.Tensor:
    """backing power chord attack maskを1ch追加する。"""
    b, _, h, w = tensor.shape
    cond = tensor.new_zeros((b, 1, h, w))
    start = patch_bar_index * TICKS_PER_BAR
    for absolute_time in blocked_onsets or ():
        relative = int(absolute_time) - start
        if 0 <= relative < h:
            cond[:, :, relative, :] = 1.0
    return torch.cat([tensor, cond], dim=1)


def postprocess_guitar_tonal(
    raw_chw: np.ndarray,
    input_chw: np.ndarray,
) -> np.ndarray:
    """ギター層のみ・入力オンセット準拠・ギター音域に制限する。"""
    constrained = constrain_guitar_from_input_onsets(
        raw_chw,
        input_chw,
        GUITAR_CATEGORY,
    )
    guitar_only = np.zeros_like(constrained)
    guitar_only[GUITAR_CATEGORY] = constrained[GUITAR_CATEGORY]
    return filter_pitch_range_chw(
        guitar_only,
        pitch_min=GUITAR_PITCH_MIN,
        pitch_max=GUITAR_PITCH_MAX,
    )


def postprocess_guitar_free(output_chw: np.ndarray) -> np.ndarray:
    """骨格モード用: 新規発音を許可し、ギター層・音域だけ整える。"""
    guitar_only = np.zeros_like(output_chw)
    guitar_only[GUITAR_CATEGORY] = output_chw[GUITAR_CATEGORY]
    return filter_pitch_range_chw(
        guitar_only,
        pitch_min=GUITAR_PITCH_MIN,
        pitch_max=GUITAR_PITCH_MAX,
    )


def predict_patches(
    model: torch.nn.Module,
    patches: list[MidiPatch],
    device: torch.device,
    *,
    input_mode: str = "onset_to_full",
    guitar_only: bool = True,
    bass_only: bool = False,
    onset_th: float = 0.3,
    sustain_th: float = 0.85,
    seed: int | None = None,
    temperature: float = 1.0,
    bpm: float = 120.0,
    blocked_power_onsets: set[int] | frozenset[int] | None = None,
    section_role: str | None = None,
    stroke_groove: str | None = None,
    lead_onset_peak: bool = True,
    dur_vel_model: torch.nn.Module | None = None,
    genre: torch.Tensor | None = None,
) -> list[MidiPatch]:
    if guitar_only and bass_only:
        raise ValueError("guitar_only と bass_only は同時に True にできません")

    is_cvae = isinstance(model, (CVAEUNet, FiLMCVAEUNet))
    if is_cvae and seed is not None:
        torch.manual_seed(seed)
    # genre: (genre_dim,) or (1, genre_dim)。genre_proj 無しモデルは無視される
    genre_b: torch.Tensor | None = None
    if genre is not None:
        genre_b = genre.to(device=device, dtype=torch.float32)
        if genre_b.dim() == 1:
            genre_b = genre_b.unsqueeze(0)

    role = getattr(model, "role", None)
    in_ch = model_in_channels(model)
    # 山取りは lead 専用。backing は onset_head 未学習でも architecture に頭があるため誤適用しない。
    is_lead = isinstance(role, str) and str(role).startswith("lead")
    use_onset_peak = (
        bool(lead_onset_peak)
        and guitar_only
        and is_lead
        and hasattr(model, "onset_head")
    )

    def _append_role_conds(tensor: torch.Tensor, *, patch_bar_index: int) -> torch.Tensor:
        if in_ch < 12:
            return tensor
        tensor = _append_bpm_cond(tensor, bpm)
        # backing: 11+BPM+groove8=20。lead: 11+BPM+power+section7=20。role で分岐。
        if role == "backing" or (role is None and stroke_groove is not None and in_ch >= 13):
            if in_ch >= 13:
                groove = stroke_groove or "eight_even"
                tensor = _append_groove_cond(tensor, groove)
        else:
            if in_ch >= 13:
                tensor = _append_power_attack_cond(
                    tensor,
                    blocked_power_onsets,
                    patch_bar_index=patch_bar_index,
                )
            if in_ch >= 20:
                tensor = _append_section_cond(tensor, section_role)
        if tensor.shape[1] != in_ch:
            raise ValueError(
                f"model expects {in_ch} input channels, got {tensor.shape[1]} "
                f"(role={role!r}, stroke_groove={stroke_groove!r})"
            )
        return tensor

    predicted: list[MidiPatch] = []
    with torch.no_grad():
        for patch in patches:
            source_tonal = patch.tonal_chw
            if input_mode == "full":
                model_input = source_tonal
            else:
                model_input = make_input_tonal(source_tonal, input_mode)

            tensor = torch.from_numpy(normalize_pianoroll(model_input)).unsqueeze(0).to(device)
            if is_cvae:
                tensor = _append_role_conds(tensor, patch_bar_index=patch.bar_index)
                sample_kw = {"temperature": temperature}
                if genre_b is not None and isinstance(model, FiLMCVAEUNet):
                    sample_kw["genre"] = genre_b
                output_t = model.sample(tensor, **sample_kw)
            else:
                if tensor.shape[1] == 11:
                    tensor = _append_role_conds(tensor, patch_bar_index=patch.bar_index)
                output_t = model(tensor)

            # 強弱・長さ・発音: soft 出力 → 各 (T,P) 0..1。無ければ None。
            vel_map: np.ndarray | None = None
            dur_map: np.ndarray | None = None
            onset_map: np.ndarray | None = None
            if hasattr(model, "vel_head"):
                vel_t = model.vel_head(output_t)
                vel_map = vel_t.squeeze(0).squeeze(0).detach().cpu().numpy()
            if hasattr(model, "dur_head"):
                dur_t = model.dur_head(output_t)
                dur_map = dur_t.squeeze(0).squeeze(0).detach().cpu().numpy()
            if use_onset_peak:
                onset_t = model.onset_head(output_t)
                onset_map = onset_t.squeeze(0).squeeze(0).detach().cpu().numpy()

            # 長さ・大きさ専用 ckpt があるときは、同じ seed で取り直して上書き
            if dur_vel_model is not None and is_cvae:
                if seed is not None:
                    torch.manual_seed(seed)
                dv_kw = {"temperature": temperature}
                if genre_b is not None and isinstance(dur_vel_model, FiLMCVAEUNet):
                    dv_kw["genre"] = genre_b
                dv_out = dur_vel_model.sample(tensor, **dv_kw)
                if hasattr(dur_vel_model, "vel_head"):
                    vel_map = (
                        dur_vel_model.vel_head(dv_out)
                        .squeeze(0)
                        .squeeze(0)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                if hasattr(dur_vel_model, "dur_head"):
                    dur_map = (
                        dur_vel_model.dur_head(dv_out)
                        .squeeze(0)
                        .squeeze(0)
                        .detach()
                        .cpu()
                        .numpy()
                    )

            output = output_t.squeeze(0).cpu().numpy()

            if guitar_only:
                masked = np.zeros_like(output)
                masked[GUITAR_CATEGORY] = output[GUITAR_CATEGORY]
                output = masked
            elif bass_only:
                masked = np.zeros_like(output)
                masked[BASS_CATEGORY] = output[BASS_CATEGORY]
                output = masked

            if guitar_only and input_mode == "onset_to_full":
                output_chw = postprocess_guitar_tonal(output, source_tonal)
            else:
                if use_onset_peak and onset_map is not None:
                    output_chw = decode_lead_onset_peak_pianoroll(
                        output,
                        onset_map,
                        category=GUITAR_CATEGORY,
                        pitch_min=GUITAR_PITCH_MIN,
                        pitch_max=GUITAR_PITCH_MAX,
                        dur_map=dur_map,
                        max_dur_ticks=int(DUR_HEAD_MAX_TICKS),
                        peak_rel_floor=0.90,
                        onset_floor=float(onset_th),
                    )
                else:
                    output_chw = denormalize_pianoroll_inference(
                        output, onset_th=onset_th, sustain_th=sustain_th
                    )
                if guitar_only:
                    output_chw = postprocess_guitar_free(output_chw)
                elif bass_only:
                    output_chw = filter_pitch_range_chw(
                        output_chw,
                        pitch_min=BASS_PITCH_MIN,
                        pitch_max=BASS_PITCH_MAX,
                    )
                    bass_masked = np.zeros_like(output_chw)
                    bass_masked[BASS_CATEGORY] = output_chw[BASS_CATEGORY]
                    output_chw = bass_masked

            # 伴奏の vel_head は未学習で ~0.5→MIDI64 になり Lead を埋める。
            # Lead 山取り: onset 自信→基準70±で強弱（dur_vel の vel は使わない。dur は dur_map）。
            if use_onset_peak and onset_map is not None:
                patch_velocity = lead_velocity_map_from_onset_confidence(
                    output_chw,
                    onset_map,
                    category=GUITAR_CATEGORY,
                )
            elif dur_vel_model is not None:
                patch_velocity = vel_map
            else:
                patch_velocity = None
            predicted.append(
                MidiPatch(
                    tonal=output_chw.transpose(1, 2, 0),
                    drum=np.zeros_like(patch.drum),
                    bar_index=patch.bar_index,
                    velocity=patch_velocity,
                )
            )
    return predicted


def _drum_event_tensor_to_patch(
    event_chw: np.ndarray,
    source_tonal: np.ndarray,
    *,
    bar_index: int,
) -> MidiPatch:
    """(3,T,P) → 互換 MidiPatch（旧 event）。1 ドラムロール。"""
    from makeData.event_schema import DRUM_FIXED_DURATION_TICKS, DRUM_K_PITCHES
    from util.event_codec import decode_drum_tensor

    hits = decode_drum_tensor(event_chw, force_delta_zero=True)
    t_len, p_len = int(source_tonal.shape[1]), int(source_tonal.shape[2])
    drum = np.zeros((t_len, p_len), dtype=np.int32)
    vel = np.zeros((t_len, p_len), dtype=np.float32)
    for h in hits:
        s = int(np.clip(h.slot, 0, t_len - 1))
        pitch = int(DRUM_K_PITCHES[h.k])
        drum[s, pitch] = 1
        dur = int(DRUM_FIXED_DURATION_TICKS.get(h.k, 1))
        for d in range(1, dur):
            if s + d < t_len:
                drum[s + d, pitch] = 2
        vel[s, pitch] = float(h.velocity)
    zeros_tonal = np.zeros_like(source_tonal)
    return MidiPatch(
        tonal=zeros_tonal.transpose(1, 2, 0),
        drum=drum,
        bar_index=bar_index,
        velocity=vel,
    )


def _drum_kit24_tensor_to_patch(
    kit_chw: np.ndarray,
    source_tonal: np.ndarray,
    *,
    bar_index: int,
    onset_th: float,
) -> MidiPatch:
    """(24,T,W) kit → 1 ドラムロール MidiPatch（form 出力用）。"""
    from util.event_codec import kit24_to_drum_roll

    drum, vel = kit24_to_drum_roll(kit_chw, onset_th=onset_th)
    t_len, p_len = int(source_tonal.shape[1]), int(source_tonal.shape[2])
    if drum.shape[0] != t_len or drum.shape[1] != p_len:
        out_d = np.zeros((t_len, p_len), dtype=np.int32)
        out_v = np.zeros((t_len, p_len), dtype=np.float32)
        h = min(t_len, drum.shape[0])
        w = min(p_len, drum.shape[1])
        out_d[:h, :w] = drum[:h, :w]
        out_v[:h, :w] = vel[:h, :w]
        drum, vel = out_d, out_v
    zeros_tonal = np.zeros_like(source_tonal)
    return MidiPatch(
        tonal=zeros_tonal.transpose(1, 2, 0),
        drum=drum,
        bar_index=bar_index,
        velocity=vel,
    )


def _append_scalar_map(tensor: torch.Tensor, value: float) -> torch.Tensor:
    """(B,C,H,W) → (B,C+1,H,W)。定数チャンネルを1本足す。"""
    b, _, h, w = tensor.shape
    cond = tensor.new_full((b, 1, h, w), float(value))
    return torch.cat([tensor, cond], dim=1)


def _bass_event_tensor_to_patch(
    event_chw: np.ndarray,
    source_tonal: np.ndarray,
    *,
    bar_index: int,
    onset_th: float = 0.35,
) -> MidiPatch:
    """(4,T,P) bass event → MidiPatch（BASS カテゴリの onset/sustain + velocity）。"""
    from util.event_codec import decode_bass_tensor

    notes = decode_bass_tensor(event_chw, onset_th=float(onset_th))
    t_len, p_len = int(source_tonal.shape[1]), int(source_tonal.shape[2])
    tonal = np.zeros_like(source_tonal)
    vel = np.zeros((t_len, p_len), dtype=np.float32)
    for n in notes:
        t0 = int(np.clip(round(float(n.slot) + float(n.delta_t)), 0, t_len - 1))
        pitch = int(np.clip(n.pitch, 0, p_len - 1))
        dur = max(1, int(n.duration_ticks))
        for d in range(dur):
            tt = t0 + d
            if tt >= t_len:
                break
            tonal[BASS_CATEGORY, tt, pitch] = 1 if d == 0 else 2
        vel[t0, pitch] = float(np.clip(n.velocity, 0.0, 1.0))
    return MidiPatch(
        tonal=tonal.transpose(1, 2, 0),
        drum=np.zeros_like(source_tonal[0], dtype=np.int32),
        bar_index=bar_index,
        velocity=vel,
    )


def predict_bass_patches(
    model: torch.nn.Module,
    patches: list[MidiPatch],
    device: torch.device,
    *,
    input_mode: str = "downbeat_chord",
    onset_th: float = 0.35,
    bpm: float = 120.0,
    genre: torch.Tensor | None = None,
    temperature: float = 1.0,
    seed: int | None = None,
) -> list[MidiPatch]:
    """bass 推論。out=4（bass_event）は decode_bass_tensor。旧 out=11 は pianoroll。"""
    is_cvae = isinstance(model, (CVAEUNet, FiLMCVAEUNet))
    in_ch = model_in_channels(model, default=12)
    out_ch = int(getattr(model, "out_channels", 11) or 11)
    if is_cvae and seed is not None:
        torch.manual_seed(int(seed))
    genre_b: torch.Tensor | None = None
    if genre is not None:
        genre_b = genre.to(device=device, dtype=torch.float32)
        if genre_b.dim() == 1:
            genre_b = genre_b.unsqueeze(0)

    # 旧 pianoroll bass
    if out_ch != BASS_EVENT_CHANNELS:
        return predict_patches(
            model,
            patches,
            device,
            input_mode=input_mode,
            guitar_only=False,
            bass_only=True,
            onset_th=onset_th,
            bpm=float(bpm),
            genre=genre_b.squeeze(0) if genre_b is not None else None,
            temperature=temperature,
            seed=seed,
        )

    from util.event_codec import bass_root_skeleton_from_chord_tonal

    predicted: list[MidiPatch] = []
    with torch.no_grad():
        for i, patch in enumerate(patches):
            if is_cvae and seed is not None:
                torch.manual_seed(int(seed) + i * 997)
            source_tonal = patch.tonal_chw
            # 学習入力は root_skeleton_tonal（cat4・値1.0）。進行骨格から同形を作る。
            # normalize(/2) は学習とずれるので event4 では掛けない。
            if input_mode == "full":
                model_input = source_tonal.astype(np.float32)
            else:
                model_input = bass_root_skeleton_from_chord_tonal(source_tonal)
            tensor = torch.from_numpy(model_input).unsqueeze(0).to(device=device, dtype=torch.float32)
            if tensor.shape[1] == 11:
                tensor = _append_bpm_cond(tensor, bpm)
            if tensor.shape[1] != in_ch:
                raise ValueError(
                    f"bass model expects {in_ch} input channels, got {tensor.shape[1]}"
                )
            if is_cvae:
                sample_kw: dict = {"temperature": temperature}
                if genre_b is not None and isinstance(model, FiLMCVAEUNet):
                    sample_kw["genre"] = genre_b
                logits = model.sample(tensor, **sample_kw)
            else:
                logits = model(tensor)
            raw = logits.squeeze(0)
            if raw.ndim == 2:
                raw = raw.unsqueeze(0)
            # onset=logits→sigmoid, delta/dur/vel=sigmoid（学習と同じ）
            onset = torch.sigmoid(raw[BASS_ONSET_CH]).detach().cpu().numpy()
            delta = torch.sigmoid(raw[BASS_DELTA_CH]).detach().cpu().numpy()
            dur = torch.sigmoid(raw[BASS_DUR_CH]).detach().cpu().numpy()
            vel = torch.sigmoid(raw[BASS_VEL_CH]).detach().cpu().numpy()
            event_chw = np.stack([onset, delta, dur, vel], axis=0)
            predicted.append(
                _bass_event_tensor_to_patch(
                    event_chw,
                    source_tonal,
                    bar_index=patch.bar_index,
                    onset_th=float(onset_th),
                )
            )
    return predicted


def predict_drum_patches(
    model: torch.nn.Module,
    patches: list[MidiPatch],
    device: torch.device,
    *,
    input_mode: str = "downbeat_chord",
    onset_th: float = 0.35,
    bpm: float = 120.0,
    beat_type: str = "eight_basic",
    density: float = 0.5,
    fill: float = 0.0,
    genre: torch.Tensor | None = None,
    temperature: float = 1.0,
    seed: int | None = None,
) -> list[MidiPatch]:
    """drum U-Net 推論。out kit24 / event3 / 1ch。最終は 1 ドラムロール。

    入力チャンネルは ckpt の in_channels に合わせる:
      18 = tonal11 + bpm1 + time_feel4 + density1 + fill1（合意・現行）
      26 = tonal11 + bpm1 + time_feel12 + density1 + fill1（旧・非推奨）
      14 = tonal11 + bpm1 + density1 + fill1（旧）
      24 = tonal11 + bpm1 + beat12（旧）
    """
    is_cvae = isinstance(model, (CVAEUNet, FiLMCVAEUNet))
    in_ch = model_in_channels(model, default=18)
    if is_cvae and seed is not None:
        torch.manual_seed(int(seed))
    genre_b: torch.Tensor | None = None
    if genre is not None:
        genre_b = genre.to(device=device, dtype=torch.float32)
        if genre_b.dim() == 1:
            genre_b = genre_b.unsqueeze(0)
    predicted: list[MidiPatch] = []
    with torch.no_grad():
        for i, patch in enumerate(patches):
            if is_cvae and seed is not None:
                torch.manual_seed(int(seed) + i * 997)
            source_tonal = patch.tonal_chw
            if input_mode == "full":
                model_input = source_tonal
            else:
                model_input = make_input_tonal(source_tonal, input_mode)

            tensor = torch.from_numpy(normalize_pianoroll(model_input)).unsqueeze(0).to(device)
            if tensor.shape[1] == 11:
                tensor = _append_bpm_cond(tensor, bpm)
            if in_ch == 18:
                # 合意: bpm → time_feel4 → density → fill
                if tensor.shape[1] == 12:
                    tensor = _append_time_feel_cond(tensor, beat_type)
                if tensor.shape[1] == 16:
                    tensor = _append_scalar_map(tensor, density)
                    tensor = _append_scalar_map(tensor, fill)
            elif in_ch == 26:
                # 旧 feel12（再学習前 ckpt 互換）
                if tensor.shape[1] == 12:
                    tensor = _append_beat_cond(tensor, beat_type)
                if tensor.shape[1] == 24:
                    tensor = _append_scalar_map(tensor, density)
                    tensor = _append_scalar_map(tensor, fill)
            elif in_ch == 14:
                if tensor.shape[1] == 12:
                    tensor = _append_scalar_map(tensor, density)
                    tensor = _append_scalar_map(tensor, fill)
            elif in_ch >= 24:
                if tensor.shape[1] == 12:
                    tensor = _append_beat_cond(tensor, beat_type)
                if in_ch >= 26 and tensor.shape[1] == 24:
                    tensor = _append_scalar_map(tensor, density)
                    tensor = _append_scalar_map(tensor, fill)
            if tensor.shape[1] != in_ch:
                raise ValueError(
                    f"drum model expects {in_ch} input channels, got {tensor.shape[1]}"
                )

            if is_cvae:
                sample_kw: dict = {"temperature": temperature}
                if genre_b is not None and isinstance(model, FiLMCVAEUNet):
                    sample_kw["genre"] = genre_b
                logits = model.sample(tensor, **sample_kw)
            else:
                logits = model(tensor)
            raw = logits.squeeze(0)
            if raw.ndim == 2:
                raw = raw.unsqueeze(0)

            n_out = int(raw.shape[0])
            if n_out >= 24:
                # kit24 → 1 ドラムロール（山取り。onset_th は山の下限のみ）
                kit = torch.sigmoid(raw[:24]).detach().cpu().numpy()
                predicted.append(
                    _drum_kit24_tensor_to_patch(
                        kit,
                        source_tonal,
                        bar_index=patch.bar_index,
                        onset_th=float(onset_th),
                    )
                )
                continue
            if n_out >= 3:
                onset_score = raw[0].detach().cpu().numpy()
                delta_u = torch.sigmoid(raw[1]).detach().cpu().numpy()
                vel_u = torch.sigmoid(raw[2]).detach().cpu().numpy()
                event_chw = np.stack([onset_score, delta_u, vel_u], axis=0)
                predicted.append(
                    _drum_event_tensor_to_patch(
                        event_chw,
                        source_tonal,
                        bar_index=patch.bar_index,
                    )
                )
                continue

            prob = torch.sigmoid(raw).detach().cpu().numpy()
            drum = (prob[0] >= onset_th).astype(np.float32)
            drum_int = (drum > 0).astype(np.int32)
            zeros_tonal = np.zeros_like(source_tonal)
            predicted.append(
                MidiPatch(
                    tonal=zeros_tonal.transpose(1, 2, 0),
                    drum=drum_int,
                    bar_index=patch.bar_index,
                )
            )
    return predicted


def run_inference(
    midi_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    *,
    identity: bool = False,
    input_mode: str = "downbeat_chord",
    guitar_only: bool = True,
    guitar_program: int = GUITAR_OVERDRIVE_PROGRAM,
    bpm: float | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_music = muspy.read_midi(midi_path)
    patches = midi_to_patches(midi_path)

    if identity:
        output_patches = patches
    else:
        model = load_model(checkpoint_path, device)
        output_patches = predict_patches(
            model, patches, device, input_mode=input_mode, guitar_only=guitar_only,
            bpm=float(bpm if bpm is not None else midi_tempo_bpm(input_music)),
        )

    music = patches_to_music(output_patches)
    if guitar_only:
        music = export_guitar_music(
            remap_tonal_program(music, guitar_program),
            program=guitar_program,
            include_drums=False,
        )

    if bpm is not None:
        music.tempos = [muspy.Tempo(time=0, qpm=float(bpm))]
    elif getattr(input_music, "tempos", None):
        music.tempos = list(input_music.tempos)
    else:
        music.tempos = [muspy.Tempo(time=0, qpm=120.0)]

    save_music(music, output_path)

    note_count = sum(len(track.notes) for track in music.tracks)
    print(f"推論結果を保存しました: {output_path}")
    print(f"ノート数: {note_count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "既存 MIDI からの変換推論。"
            "新規バッキング生成は generate_backing.py"
            "（進行・キー・BPM は CLI で指定せず分布からサンプル）。"
        ),
    )
    parser.add_argument(
        "--midi",
        type=Path,
        default=MIDI_DIR / "backing_marusa_C_bpm100_8bars_skeleton.mid",
        help="入力 MIDI",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=resolve_part_checkpoint("backing"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="未指定時は midi/<入力名>_generated.mid",
    )
    parser.add_argument(
        "--input-mode",
        choices=INFERENCE_MODES,
        default="downbeat_chord",
        help="downbeat_chord=骨格抽出して生成（推奨）, full=入力をそのままモデルへ, onset_to_full=発音点固定",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="出力テンポ（未指定時は入力 MIDI のテンポ、なければ 120）",
    )
    parser.add_argument(
        "--all-categories",
        action="store_true",
        help="ギター層以外のチャンネルも出力に含める",
    )
    parser.add_argument(
        "--identity",
        action="store_true",
        help="モデルを使わずパッチをそのまま MIDI に戻す",
    )
    parser.add_argument(
        "--guitar-program",
        type=int,
        default=GUITAR_OVERDRIVE_PROGRAM,
        help="DAW 出力の GM program（29=オーバードライブ, 27=クリーン, 30=ディストーション）",
    )
    args = parser.parse_args()

    output_path = args.output or generated_midi_path(args.midi)

    run_inference(
        args.midi,
        args.checkpoint,
        output_path,
        identity=args.identity,
        input_mode=args.input_mode,
        guitar_only=not args.all_categories,
        guitar_program=args.guitar_program,
        bpm=args.bpm,
    )


if __name__ == "__main__":
    main()
