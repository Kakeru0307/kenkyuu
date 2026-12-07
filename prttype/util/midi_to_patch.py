"""MIDI を ViTex 互換の 128x128 パッチ列に変換する。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import muspy
import numpy as np

TICKS_PER_BAR = 16
PATCH_BARS = 8
PATCH_TICKS = PATCH_BARS * TICKS_PER_BAR
NUM_CATEGORIES = 11


@dataclass
class MidiPatch:
    tonal: np.ndarray
    drum: np.ndarray
    bar_index: int
    # 任意: (128, 128) time x pitch、0..1。onset セルの強弱（vel_head）
    velocity: np.ndarray | None = None

    @property
    def tonal_chw(self) -> np.ndarray:
        """(11, 128, 128) = C, time, pitch"""
        return self.tonal.transpose(2, 0, 1)

    @property
    def drum_chw(self) -> np.ndarray:
        """(1, 128, 128) = C, time, pitch"""
        return self.drum[np.newaxis, ...]


def _category(program: int) -> int:
    category = program // 8
    return min(category, NUM_CATEGORIES - 1)


def _collect_tonal_notes(music: muspy.Music) -> np.ndarray:
    notes_list: list[list[int]] = []
    for track in music.tracks:
        if track.is_drum:
            continue
        category = _category(track.program)
        for note in track:
            duration = note.duration + int(note.duration == 0)
            notes_list.append([note.time, note.pitch, category, duration])

    if not notes_list:
        return np.zeros((0, 4), dtype=np.int32)

    notes = np.array(notes_list, dtype=np.int32)
    return notes[notes[:, 0].argsort()]


def _collect_drum_notes(music: muspy.Music) -> np.ndarray:
    notes_list: list[list[int]] = []
    for track in music.tracks:
        if not track.is_drum:
            continue
        for note in track:
            duration = note.duration + int(note.duration == 0)
            notes_list.append([note.time, note.pitch, duration])

    if not notes_list:
        return np.zeros((0, 3), dtype=np.int32)

    notes = np.array(notes_list, dtype=np.int32)
    return notes[notes[:, 0].argsort()]


def _render_tonal_patch(tonal_notes: np.ndarray, bar_index: int) -> np.ndarray:
    """(128, 128, 11) = time, pitch, category"""
    pianoroll = np.zeros((PATCH_TICKS, 128, NUM_CATEGORIES), dtype=np.int32)
    start_tick = bar_index * TICKS_PER_BAR

    for onset, pitch, category, duration in tonal_notes:
        w = int(onset - start_tick)
        if w < 0 or w >= PATCH_TICKS:
            continue
        dw = int(duration - 1)
        end_w = min(w + dw, PATCH_TICKS)
        pianoroll[w, pitch, category] = 1
        if end_w > w + 1:
            pianoroll[w + 1 : end_w, pitch, category] = 2

    return pianoroll


def _render_drum_patch(drum_notes: np.ndarray, bar_index: int) -> np.ndarray:
    """(128, 128) = time, pitch"""
    pianoroll = np.zeros((PATCH_TICKS, 128), dtype=np.int32)
    start_tick = bar_index * TICKS_PER_BAR

    for onset, pitch, duration in drum_notes:
        w = int(onset - start_tick)
        if w < 0 or w >= PATCH_TICKS:
            continue
        dw = int(duration - 1)
        end_w = min(w + dw, PATCH_TICKS)
        pianoroll[w, pitch] = 1
        if end_w > w + 1:
            pianoroll[w + 1 : end_w, pitch] = 2

    return pianoroll


def midi_to_patches(midi_path: str | Path) -> list[MidiPatch]:
    """MIDI → 8小節パッチ（非重複・stride=PATCH_BARS）。

    旧実装は hop=1 のスライド窓＋ ``(end//16)+1`` で、
    8小節でも patches:2、長尺では重ね書きでリード複音化するバグがあった。
    """
    music = muspy.read_midi(midi_path).adjust_resolution(4)
    tonal_notes = _collect_tonal_notes(music)
    drum_notes = _collect_drum_notes(music)

    end_time = int(music.get_end_time())
    if end_time <= 0:
        return []
    # 切り上げ小節数（終端ぴったり 128tick=8小節 → 8。旧 +1 は過剰）
    bar_num = (end_time + TICKS_PER_BAR - 1) // TICKS_PER_BAR
    num_patches = (bar_num + PATCH_BARS - 1) // PATCH_BARS

    patches: list[MidiPatch] = []
    for i in range(num_patches):
        bar_index = i * PATCH_BARS
        tonal = _render_tonal_patch(tonal_notes, bar_index)
        drum = _render_drum_patch(drum_notes, bar_index)
        patches.append(MidiPatch(tonal=tonal, drum=drum, bar_index=bar_index))

    return patches


def normalize_pianoroll(pianoroll: np.ndarray) -> np.ndarray:
    """0/1/2 を 0.0/0.5/1.0 に変換。"""
    return pianoroll.astype(np.float32) / 2.0


def denormalize_pianoroll(values: np.ndarray) -> np.ndarray:
    """連続値を 0/1/2 に戻す。"""
    quantized = np.zeros_like(values, dtype=np.int32)
    quantized[values >= 0.25] = 1
    quantized[values >= 0.75] = 2
    return quantized


def denormalize_pianoroll_inference(
    values: np.ndarray,
    *,
    onset_th: float = 0.5,
    sustain_th: float = 0.85,
) -> np.ndarray:
    """推論用: しきい値で 0/1/2 に量子化する。

    onset_th を下げると弱い発音も拾う（単音リードなど値が低い出力向け）。
    """
    quantized = np.zeros_like(values, dtype=np.int32)
    quantized[values >= onset_th] = 1
    quantized[values >= sustain_th] = 2
    return quantized


# lead 山取り強弱: 基準 MIDI 70、onset 自信で上下（decode 側）
LEAD_VEL_BASE = 70
LEAD_VEL_MIN = 50
LEAD_VEL_MAX = 100
LEAD_VEL_SCORE_REF = 0.55
LEAD_VEL_HALF_RANGE = 30


def lead_velocity_map_from_onset_confidence(
    output_chw: np.ndarray,
    onset_map: np.ndarray,
    *,
    category: int,
    base: int = LEAD_VEL_BASE,
    vel_min: int = LEAD_VEL_MIN,
    vel_max: int = LEAD_VEL_MAX,
    half_range: int = LEAD_VEL_HALF_RANGE,
) -> np.ndarray:
    """発音セルに onset 自信→velocity(0..1)。基準 base、パッチ内相対で ±half_range。

    山取り後の onset は絶対値が高く寄りがちなので、パッチ内 min–max で伸ばして
    基準の上下に振る。patch_to_midi は map*127 するので MIDI/127 を書く。
    """
    cat = np.asarray(output_chw[int(category)], dtype=np.int32)
    onset = np.asarray(onset_map, dtype=np.float32)
    if onset.ndim == 3:
        onset = onset[0]
    n_ticks, n_pitches = cat.shape
    vel = np.zeros((n_ticks, n_pitches), dtype=np.float32)
    cells: list[tuple[int, int, float]] = []
    for t in range(n_ticks):
        for p in range(n_pitches):
            if int(cat[t, p]) != 1:
                continue
            if onset.shape == cat.shape:
                score = float(onset[t].max())
            else:
                score = float(LEAD_VEL_SCORE_REF)
            cells.append((t, p, score))
    if not cells:
        return vel
    scores = [s for _, _, s in cells]
    lo_s = float(min(scores))
    hi_s = float(max(scores))
    lo = max(1, int(vel_min))
    hi = min(127, int(vel_max))
    mid = int(base)
    span = max(1, int(half_range))
    for t, p, score in cells:
        if hi_s - lo_s < 1e-6:
            midi_i = mid
        else:
            unit = (score - lo_s) / (hi_s - lo_s)  # 0..1
            midi_i = int(round(mid + (unit - 0.5) * 2.0 * span))
        midi_i = int(max(lo, min(hi, midi_i)))
        vel[t, p] = float(midi_i) / 127.0
    return vel

def decode_lead_onset_peak_pianoroll(
    raw_chw: np.ndarray,
    onset_map: np.ndarray,
    *,
    category: int,
    pitch_min: int,
    pitch_max: int,
    dur_map: np.ndarray | None = None,
    max_dur_ticks: int = 32,
    peak_rel_floor: float = 0.90,
    onset_floor: float = 0.0,
) -> np.ndarray:
    """リード用: 発音は時刻方向1本の山、音高は soft、長さは dur（次の山までで切る）。

    音高ごとに山を取るとほぼ毎グリッド発音になるため、onset を音高方向に max で潰してから山を取る。
    弱い山 = パッチ内の最大山に対する相対高さ peak_rel_floor 未満、または onset_floor 未満。
    既定 0.90（旧 0.95 より少し緩い）。
    """
    if raw_chw.ndim != 3:
        raise ValueError(f"raw_chw must be (C,T,P), got {raw_chw.shape}")
    cat = np.asarray(raw_chw[int(category)], dtype=np.float32)
    onset = np.asarray(onset_map, dtype=np.float32)
    if onset.ndim == 3:
        onset = onset[0]
    if onset.shape != cat.shape:
        raise ValueError(f"onset_map shape {onset.shape} != cat {cat.shape}")
    n_ticks, n_pitches = cat.shape
    lo = max(0, int(pitch_min))
    hi = min(n_pitches - 1, int(pitch_max))
    out = np.zeros_like(raw_chw, dtype=np.int32)
    if lo > hi or n_ticks == 0:
        return out

    dur = None
    if dur_map is not None:
        dur = np.asarray(dur_map, dtype=np.float32)
        if dur.ndim == 3:
            dur = dur[0]
        if dur.shape != cat.shape:
            raise ValueError(f"dur_map shape {dur.shape} != cat {cat.shape}")
    max_d = max(1, int(max_dur_ticks))
    rel = max(0.0, float(peak_rel_floor))

    # 時刻方向の1本: 音高 max。山 = 左より大 & 右以上 & 正。
    env = onset[:, lo : hi + 1].max(axis=1)
    candidates: list[tuple[float, int]] = []
    for t in range(n_ticks):
        v = float(env[t])
        left = float(env[t - 1]) if t > 0 else -1.0
        right = float(env[t + 1]) if t + 1 < n_ticks else -1.0
        if v > left and v >= right and v > 0.0:
            candidates.append((v, t))
    if not candidates:
        return out

    peak_max = max(v for v, _ in candidates)
    floor = max(peak_max * rel, float(onset_floor))
    peak_times = sorted(t for v, t in candidates if v >= floor)

    for i, t in enumerate(peak_times):
        # 音高は soft（音並び）の強い音高
        p = int(lo + np.argmax(cat[t, lo : hi + 1]))
        next_t = peak_times[i + 1] if i + 1 < len(peak_times) else n_ticks
        if dur is not None:
            length = max(1, int(round(float(dur[t, p]) * max_d)))
        else:
            length = max(1, next_t - t)
        length = min(length, next_t - t, n_ticks - t)
        out[int(category), t, p] = 1
        for dt in range(1, length):
            out[int(category), t + dt, p] = 2
    return out


def constrain_category_to_input_onsets(
    predicted_chw: np.ndarray,
    input_chw: np.ndarray,
    category: int,
) -> np.ndarray:
    """入力の発音点に対応する音だけを残し、それ以外の予測オンセットを除去する。"""
    out = np.zeros_like(predicted_chw)
    input_cat = input_chw[category]
    pred_cat = predicted_chw[category]

    for pitch in range(predicted_chw.shape[2]):
        for time in range(predicted_chw.shape[1]):
            if input_cat[time, pitch] != 1:
                continue
            t = time
            while t < predicted_chw.shape[1] and pred_cat[t, pitch] > 0:
                out[category, t, pitch] = pred_cat[t, pitch]
                t += 1

    return out


def constrain_guitar_from_input_onsets(
    raw_chw: np.ndarray,
    input_chw: np.ndarray,
    category: int,
    *,
    sustain_threshold: float = 0.35,
) -> np.ndarray:
    """入力オンセットを固定し、音価だけモデル出力から決める。"""
    out = np.zeros(raw_chw.shape, dtype=np.int32)
    input_cat = input_chw[category]
    pred_cat = raw_chw[category]

    for pitch in range(raw_chw.shape[2]):
        for time in range(raw_chw.shape[1]):
            if input_cat[time, pitch] != 1:
                continue
            out[category, time, pitch] = 1
            t = time + 1
            while t < raw_chw.shape[1] and pred_cat[t, pitch] >= sustain_threshold:
                out[category, t, pitch] = 2 if pred_cat[t, pitch] >= 0.75 else 1
                t += 1

    return out


def filter_pitch_range_chw(
    tonal_chw: np.ndarray,
    *,
    pitch_min: int,
    pitch_max: int,
) -> np.ndarray:
    """指定音域外のピッチをゼロにする。"""
    filtered = tonal_chw.copy()
    if pitch_min > 0:
        filtered[:, :, :pitch_min] = 0
    if pitch_max < 127:
        filtered[:, :, pitch_max + 1 :] = 0
    return filtered


def save_patches(patches: list[MidiPatch], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for patch in patches:
        stem = f"bar{patch.bar_index:04d}"
        np.save(output_dir / f"{stem}_tonal.npy", patch.tonal_chw)
        np.save(output_dir / f"{stem}_drum.npy", patch.drum_chw)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    midi_path = root / "midi" / "backing_marusa_C_bpm100_8bars_skeleton.mid"
    out_dir = root / "data" / "patches" / "backing_demo"

    patch_list = midi_to_patches(midi_path)
    save_patches(patch_list, out_dir)
    first = patch_list[0]
    print(f"パッチ数: {len(patch_list)}")
    print(f"tonal shape: {first.tonal_chw.shape}, drum shape: {first.drum_chw.shape}")
    print(f"保存先: {out_dir}")
