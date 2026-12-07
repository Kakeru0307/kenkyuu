"""スロット・イベント ↔ (C,T,P) テンソル／MIDIノート。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pretty_midi as pm

from makeData.event_schema import (
    BASS_DELTA_CH,
    BASS_DUR_CH,
    BASS_DUR_MAX_TICKS,
    BASS_EVENT_CHANNELS,
    BASS_ONSET_CH,
    BASS_PITCH_MAX,
    BASS_PITCH_MIN,
    BASS_VEL_CH,
    DELTA_T_MAX,
    DELTA_T_MIN,
    DRUM_DELTA_CH,
    DRUM_EVENT_CHANNELS,
    DRUM_FIXED_DURATION_TICKS,
    DRUM_KIT_24_PITCHES,
    DRUM_K_PITCHES,
    DRUM_ONSET_CH,
    DRUM_VEL_CH,
    N_DRUM_KIT,
    PATCH_SLOTS,
    SLOTS_PER_BAR,
    clamp_delta_t,
    delta_t_to_unit,
    map_gm_to_kit24,
    map_roland_to_k,
    unit_to_delta_t,
)


@dataclass(frozen=True)
class DrumHit:
    slot: int
    k: int
    delta_t: float
    velocity: float  # 0-1


@dataclass(frozen=True)
class BassNote:
    slot: int
    pitch: int
    delta_t: float
    velocity: float  # 0-1
    duration_ticks: int


def _seconds_per_slot(bpm: float) -> float:
    # 16th note at bpm
    return (60.0 / float(bpm)) / 4.0


def drum_hits_from_pretty_midi(
    midi: pm.PrettyMIDI,
    *,
    bpm: float,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> list[DrumHit]:
    """GMD MIDI → DrumHit（Roland map）。"""
    sps = _seconds_per_slot(bpm)
    t0 = float(start_slot) * sps
    t1 = float(start_slot + n_slots) * sps
    hits: list[DrumHit] = []
    for inst in midi.instruments:
        if not inst.is_drum and inst.program != 0:
            # GMD は channel 10; pretty_midi は is_drum True が多い
            pass
        notes = inst.notes
        for n in notes:
            if n.start < t0 or n.start >= t1:
                continue
            k = map_roland_to_k(int(n.pitch))
            if k is None:
                continue
            rel = (float(n.start) - t0) / sps
            slot_local = int(np.floor(rel + 1e-8))
            if slot_local < 0 or slot_local >= n_slots:
                continue
            dt = clamp_delta_t(rel - float(slot_local))
            vel = float(np.clip(n.velocity / 127.0, 0.0, 1.0))
            hits.append(
                DrumHit(
                    slot=start_slot + slot_local,
                    k=k,
                    delta_t=dt,
                    velocity=vel,
                )
            )
    return hits


def encode_drum_hits(
    hits: list[DrumHit],
    *,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> np.ndarray:
    """→ (3, T, 128) float32。旧 event 表現（互換用）。"""
    out = np.zeros((DRUM_EVENT_CHANNELS, n_slots, 128), dtype=np.float32)
    for h in hits:
        s = int(h.slot) - int(start_slot)
        if s < 0 or s >= n_slots:
            continue
        pitch = int(DRUM_K_PITCHES[h.k])
        # 同一 (slot,k) は後勝ち（vel 大きい方を残す）
        if out[DRUM_ONSET_CH, s, pitch] > 0 and out[DRUM_VEL_CH, s, pitch] >= h.velocity:
            continue
        out[DRUM_ONSET_CH, s, pitch] = 1.0
        out[DRUM_DELTA_CH, s, pitch] = delta_t_to_unit(h.delta_t)
        out[DRUM_VEL_CH, s, pitch] = float(h.velocity)
    return out


def encode_drum_kit24(
    midi: pm.PrettyMIDI,
    *,
    bpm: float,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> tuple[np.ndarray, int]:
    """→ ((24,T,128) float32 vel/onset, n_hits)。合意の kit 24ch 表現。"""
    sps = _seconds_per_slot(bpm)
    t0 = float(start_slot) * sps
    t1 = float(start_slot + n_slots) * sps
    out = np.zeros((N_DRUM_KIT, n_slots, 128), dtype=np.float32)
    n_hits = 0
    drum_insts = [inst for inst in midi.instruments if inst.is_drum and inst.notes]
    if not drum_insts:
        # GMD 一部は is_drum 未設定 → 全ノートを GM kit マップで拾う
        drum_insts = [inst for inst in midi.instruments if inst.notes]
    for inst in drum_insts:
        for n in inst.notes:
            if n.start < t0 or n.start >= t1:
                continue
            kit = map_gm_to_kit24(int(n.pitch))
            if kit is None:
                continue
            rel = (float(n.start) - t0) / sps
            s = int(np.floor(rel))
            if s < 0 or s >= n_slots:
                continue
            vel = float(np.clip(n.velocity / 127.0, 0.0, 1.0))
            # 幅方向は 0 列に集約（U-Net 空間サイズは 128 維持）
            if out[kit, s, 0] >= vel:
                continue
            out[kit, s, 0] = vel
            n_hits += 1
    return out, n_hits


# kit24 ch → 小節あたり上限（旧 event の密度制約に合わせる）
_KIT24_MAX_HITS_PER_BAR: dict[int, int] = {
    0: 4,
    1: 4,  # kick
    2: 4,
    3: 4,
    4: 4,
    5: 4,  # stick / snare / clap
    6: 2,
    8: 2,
    10: 2,
    12: 2,
    13: 2,
    15: 2,  # toms
    7: 8,
    9: 8,  # closed / pedal HH
    11: 4,  # open HH
    14: 2,
    20: 2,
    22: 2,  # crash / splash
    16: 4,
    18: 2,
    23: 4,  # ride / bell
    17: 2,
    19: 4,
    21: 2,  # chinese / tamb / cowbell
}


def kit24_to_drum_roll(
    kit: np.ndarray,
    *,
    onset_th: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(24,T,W) → (T,128) drum grid + velocity。1 ドラムロール用。

    時間方向の局所最大のみ残し、小節あたり本数で切る（絶対閾値デコードはしない）。
    onset_th>0 のときは山のスコア下限としてだけ使う。
    """
    arr = np.asarray(kit, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    n_ch, t_len, _ = arr.shape
    drum = np.zeros((t_len, 128), dtype=np.int32)
    vel = np.zeros((t_len, 128), dtype=np.float32)
    th = float(onset_th)
    for ch in range(min(n_ch, N_DRUM_KIT)):
        pitch = int(DRUM_KIT_24_PITCHES[ch])
        score = arr[ch].max(axis=-1)
        peaks = _local_max_mask(score)
        max_per_bar = int(_KIT24_MAX_HITS_PER_BAR.get(ch, 4))
        keep = np.zeros(t_len, dtype=bool)
        for bar0 in range(0, t_len, SLOTS_PER_BAR):
            bar1 = min(t_len, bar0 + SLOTS_PER_BAR)
            idx = np.where(peaks[bar0:bar1])[0] + bar0
            if idx.size == 0:
                continue
            if th > 0.0:
                idx = idx[score[idx] >= th]
            if idx.size == 0:
                continue
            if idx.size > max_per_bar:
                order = np.argsort(score[idx])[::-1][:max_per_bar]
                idx = idx[order]
            keep[idx] = True
        for s in np.where(keep)[0]:
            s = int(s)
            v = float(score[s])
            drum[s, pitch] = 1
            vel[s, pitch] = v
    return drum, vel


def _local_max_mask(score: np.ndarray) -> np.ndarray:
    """1D スコアの狭義局所最大。絶対しきい値は使わない。"""
    s = np.asarray(score, dtype=np.float32).reshape(-1)
    t = int(s.shape[0])
    mask = np.zeros(t, dtype=bool)
    if t == 0:
        return mask
    if t == 1:
        mask[0] = True
        return mask
    if s[0] > s[1]:
        mask[0] = True
    if s[t - 1] > s[t - 2]:
        mask[t - 1] = True
    for i in range(1, t - 1):
        if s[i] > s[i - 1] and s[i] > s[i + 1]:
            mask[i] = True
    return mask


# 小節(=16 slot)あたりの上限。値しきい値ではなく密度の構造制約。
_DRUM_MAX_HITS_PER_BAR: dict[int, int] = {
    0: 4,  # kick
    1: 4,  # snare
    2: 8,  # chh
    3: 4,  # ohh
    4: 2,
    5: 2,
    6: 2,
    7: 2,  # crash
    8: 4,  # ride
}


def decode_drum_tensor(
    tensor: np.ndarray,
    *,
    force_delta_zero: bool = True,
) -> list[DrumHit]:
    """(3,T,P) → hits。

    イベント化は各 k の時間方向局所最大のみ（onset_th なし）。
    既定では Δt=0（16分スロット位置）。
    """
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"expected (3,T,P), got {arr.shape}")
    _, t_len, _ = arr.shape
    hits: list[DrumHit] = []
    for k, pitch in enumerate(DRUM_K_PITCHES):
        score = arr[DRUM_ONSET_CH, :, int(pitch)]
        peaks = _local_max_mask(score)
        # 小節ごとにスコア上位だけ残す
        max_per_bar = int(_DRUM_MAX_HITS_PER_BAR.get(k, 4))
        keep = np.zeros(t_len, dtype=bool)
        for bar0 in range(0, t_len, SLOTS_PER_BAR):
            bar1 = min(t_len, bar0 + SLOTS_PER_BAR)
            idx = np.where(peaks[bar0:bar1])[0] + bar0
            if idx.size == 0:
                continue
            if idx.size > max_per_bar:
                order = np.argsort(score[idx])[::-1][:max_per_bar]
                idx = idx[order]
            keep[idx] = True
        for s in np.where(keep)[0]:
            s = int(s)
            if force_delta_zero:
                dt = 0.0
            else:
                dt = unit_to_delta_t(float(arr[DRUM_DELTA_CH, s, pitch]))
            hits.append(
                DrumHit(
                    slot=s,
                    k=k,
                    delta_t=dt,
                    velocity=float(np.clip(arr[DRUM_VEL_CH, s, pitch], 0.0, 1.0)),
                )
            )
    hits.sort(key=lambda h: (h.slot, h.k))
    return hits


def drum_hits_to_pretty_midi(
    hits: list[DrumHit],
    *,
    bpm: float,
) -> pm.PrettyMIDI:
    sps = _seconds_per_slot(bpm)
    midi = pm.PrettyMIDI(initial_tempo=bpm)
    inst = pm.Instrument(program=0, is_drum=True, name="Drums")
    for h in hits:
        start = (float(h.slot) + float(h.delta_t)) * sps
        dur_ticks = int(DRUM_FIXED_DURATION_TICKS.get(h.k, 1))
        end = start + dur_ticks * sps
        inst.notes.append(
            pm.Note(
                velocity=int(np.clip(round(h.velocity * 127.0), 1, 127)),
                pitch=int(DRUM_K_PITCHES[h.k]),
                start=float(start),
                end=float(max(end, start + 1e-3)),
            )
        )
    midi.instruments.append(inst)
    return midi


def bass_notes_from_instrument(
    inst: pm.Instrument,
    *,
    bpm: float,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> list[BassNote]:
    sps = _seconds_per_slot(bpm)
    t0 = float(start_slot) * sps
    t1 = float(start_slot + n_slots) * sps
    notes: list[BassNote] = []
    for n in inst.notes:
        if n.start < t0 or n.start >= t1:
            continue
        pitch = int(n.pitch)
        if pitch < BASS_PITCH_MIN - 5 or pitch > BASS_PITCH_MAX + 5:
            continue
        pitch = int(np.clip(pitch, BASS_PITCH_MIN, BASS_PITCH_MAX))
        rel = (float(n.start) - t0) / sps
        slot_local = int(np.floor(rel + 1e-8))
        if slot_local < 0 or slot_local >= n_slots:
            continue
        dt = clamp_delta_t(rel - float(slot_local))
        dur_ticks = int(
            np.clip(round((float(n.end) - float(n.start)) / sps), 1, BASS_DUR_MAX_TICKS)
        )
        notes.append(
            BassNote(
                slot=start_slot + slot_local,
                pitch=pitch,
                delta_t=dt,
                velocity=float(np.clip(n.velocity / 127.0, 0.0, 1.0)),
                duration_ticks=dur_ticks,
            )
        )
    return notes


def encode_bass_notes(
    notes: list[BassNote],
    *,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> np.ndarray:
    """→ (4,T,128)。スロット単音。"""
    out = np.zeros((BASS_EVENT_CHANNELS, n_slots, 128), dtype=np.float32)
    for n in notes:
        s = int(n.slot) - int(start_slot)
        if s < 0 or s >= n_slots:
            continue
        p = int(n.pitch)
        if out[BASS_ONSET_CH, s, p] > 0 and out[BASS_VEL_CH, s, p] >= n.velocity:
            continue
        if out[BASS_ONSET_CH, s].any():
            out[:, s, :] = 0.0
        out[BASS_ONSET_CH, s, p] = 1.0
        out[BASS_DELTA_CH, s, p] = delta_t_to_unit(n.delta_t)
        out[BASS_DUR_CH, s, p] = float(n.duration_ticks) / float(BASS_DUR_MAX_TICKS)
        out[BASS_VEL_CH, s, p] = float(n.velocity)
    return out


def root_skeleton_tonal(notes_enc: np.ndarray) -> np.ndarray:
    """target onset から拍頭ルート骨格（cat4=bass）を作る。学習入力と同形。"""
    tonal = np.zeros((11, PATCH_SLOTS, 128), dtype=np.float32)
    cat = 4  # bass category (GM 32–39 → //8)
    onset = np.asarray(notes_enc, dtype=np.float32)[BASS_ONSET_CH]
    for s in range(0, PATCH_SLOTS, 4):
        window = onset[s : s + 4]
        if not window.any():
            continue
        flat = np.argwhere(window > 0.5)
        if len(flat) == 0:
            continue
        p = int(flat[0][1])
        tonal[cat, s, p] = 1.0
    return tonal


def _fold_bass_pitch(pitch: int) -> int:
    p = int(pitch)
    while p < BASS_PITCH_MIN:
        p += 12
    while p > BASS_PITCH_MAX:
        p -= 12
    return int(np.clip(p, BASS_PITCH_MIN, BASS_PITCH_MAX))


def bass_root_skeleton_from_chord_tonal(tonal_chw: np.ndarray) -> np.ndarray:
    """進行骨格 tonal から学習と同形の bass cat4 拍頭ルート骨格を作る。

    各小節の最低音をベース音域へ移し、拍頭（4slot）に置く。
    """
    arr = np.asarray(tonal_chw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"expected (C,T,P), got {arr.shape}")
    t_len = int(arr.shape[1])
    active = arr.max(axis=0)
    tonal = np.zeros((11, t_len, 128), dtype=np.float32)
    cat = 4
    for bar_start in range(0, t_len, SLOTS_PER_BAR):
        bar_end = min(bar_start + SLOTS_PER_BAR, t_len)
        window = active[bar_start:bar_end]
        if not (window > 0).any():
            continue
        flat = np.argwhere(window > 0)
        p = _fold_bass_pitch(int(flat[0][1]))
        for s in range(bar_start, bar_end, 4):
            tonal[cat, s, p] = 1.0
    return tonal


def decode_bass_tensor(
    tensor: np.ndarray,
    *,
    onset_th: float = 0.5,
) -> list[BassNote]:
    arr = np.asarray(tensor, dtype=np.float32)
    _, t_len, _ = arr.shape
    notes: list[BassNote] = []
    for s in range(t_len):
        for p in range(BASS_PITCH_MIN, BASS_PITCH_MAX + 1):
            if arr[BASS_ONSET_CH, s, p] < onset_th:
                continue
            dur = int(
                np.clip(
                    round(float(arr[BASS_DUR_CH, s, p]) * BASS_DUR_MAX_TICKS),
                    1,
                    BASS_DUR_MAX_TICKS,
                )
            )
            notes.append(
                BassNote(
                    slot=s,
                    pitch=p,
                    delta_t=unit_to_delta_t(float(arr[BASS_DELTA_CH, s, p])),
                    velocity=float(np.clip(arr[BASS_VEL_CH, s, p], 0.0, 1.0)),
                    duration_ticks=dur,
                )
            )
            break
    return notes
