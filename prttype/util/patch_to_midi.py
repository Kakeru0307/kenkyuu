"""ViTex 互換パッチから MIDI を再構成する。"""

from __future__ import annotations

from pathlib import Path

import muspy
import numpy as np

from util.midi_to_patch import (
    NUM_CATEGORIES,
    MidiPatch,
    denormalize_pianoroll,
)
from util.program_utils import program_for_category

# Lead は onset 自信マップ（基準〜70）。伴奏はノート数が多いので一段下げてリードを前に出す。
DEFAULT_VELOCITY = 80
BACKING_DEFAULT_VELOCITY = 55
DEFAULT_RESOLUTION = 4


def _velocity_at(
    velocity_map: np.ndarray | None,
    time_in_patch: int,
    pitch: int,
    *,
    default_velocity: int = DEFAULT_VELOCITY,
) -> int:
    """velocity_map が (128,128) 0..1 なら MIDI 1..127。無ければ既定。"""
    fallback = int(default_velocity)
    if velocity_map is None:
        return fallback
    t = int(time_in_patch)
    p = int(pitch)
    if t < 0 or t >= velocity_map.shape[0] or p < 0 or p >= velocity_map.shape[1]:
        return fallback
    v = float(velocity_map[t, p])
    if v <= 0.0:
        return fallback
    return int(max(1, min(127, round(v * 127.0))))


def _extract_notes_from_channel(
    channel: np.ndarray,
    bar_index: int,
    onset_segment_ticks: int = 0,
    velocity_map: np.ndarray | None = None,
    *,
    default_velocity: int = DEFAULT_VELOCITY,
) -> list[muspy.Note]:
    """channel: (128, 128) time x pitch with values 0/1/2.

    Active blobs with no sustain value (2) — i.e. all-onset blobs produced
    by a model that hasn't learned the onset/sustain distinction — are split
    into onset_segment_ticks-tick segments so continuous activation becomes
    discrete strokes (e.g. 2 ticks = 8th, 4 ticks = quarter at resolution 4).

    onset_segment_ticks <= 0: do not split (one note per contiguous blob).

    Blobs that contain any sustain (2) use the classic 2→1 re-attack rule.
    """
    notes: list[muspy.Note] = []
    start_tick = bar_index * 16
    seg = int(onset_segment_ticks)

    for pitch in range(128):
        row = channel[:, pitch]
        w = 0
        while w < 128:
            if row[w] == 0:
                w += 1
                continue

            # Collect the entire contiguous active run.
            blob_start = w
            while w < 128 and row[w] != 0:
                w += 1
            blob_end = w

            blob = row[blob_start:blob_end]
            has_sustain = bool((blob == 2).any())

            if has_sustain:
                # Classic 2 → 1 re-attack logic for proper onset/sustain blobs.
                pos = blob_start
                while pos < blob_end:
                    note_start = pos
                    prev = int(row[pos])
                    pos += 1
                    while pos < blob_end:
                        val = int(row[pos])
                        if val == 1 and prev == 2:
                            break
                        prev = val
                        pos += 1
                    duration = pos - note_start
                    notes.append(
                        muspy.Note(
                            time=start_tick + note_start,
                            pitch=pitch,
                            velocity=_velocity_at(
                                velocity_map,
                                note_start,
                                pitch,
                                default_velocity=default_velocity,
                            ),
                            duration=max(1, duration),
                        )
                    )
            else:
                # All-onset blob: optional equal split (seg<=0 → keep whole blob).
                if seg <= 0:
                    notes.append(
                        muspy.Note(
                            time=start_tick + blob_start,
                            pitch=pitch,
                            velocity=_velocity_at(
                                velocity_map,
                                blob_start,
                                pitch,
                                default_velocity=default_velocity,
                            ),
                            duration=max(1, blob_end - blob_start),
                        )
                    )
                else:
                    pos = blob_start
                    while pos < blob_end:
                        chunk_end = min(pos + seg, blob_end)
                        notes.append(
                            muspy.Note(
                                time=start_tick + pos,
                                pitch=pitch,
                                velocity=_velocity_at(
                                    velocity_map,
                                    pos,
                                    pitch,
                                    default_velocity=default_velocity,
                                ),
                                duration=max(1, chunk_end - pos),
                            )
                        )
                        pos = chunk_end

    return notes


def sustain_origin_note_keys_from_channel(
    channel: np.ndarray,
    bar_index: int,
) -> set[tuple[int, int]]:
    """Blob 内に 2 がある経路から出るノートの (time, pitch)。

    ``_extract_notes_from_channel`` の sustain 分岐と同じ切り方。
    """
    keys: set[tuple[int, int]] = set()
    start_tick = bar_index * 16
    for pitch in range(128):
        row = channel[:, pitch]
        w = 0
        while w < 128:
            if row[w] == 0:
                w += 1
                continue
            blob_start = w
            while w < 128 and row[w] != 0:
                w += 1
            blob_end = w
            blob = row[blob_start:blob_end]
            if not bool((blob == 2).any()):
                continue
            pos = blob_start
            while pos < blob_end:
                note_start = pos
                prev = int(row[pos])
                pos += 1
                while pos < blob_end:
                    val = int(row[pos])
                    if val == 1 and prev == 2:
                        break
                    prev = val
                    pos += 1
                keys.add((start_tick + note_start, pitch))
    return keys


def sustain_origin_note_keys_from_patches(
    patches: list[MidiPatch],
    *,
    category: int | None = None,
) -> set[tuple[int, int]]:
    """パッチ群から sustain(2) 由来ノートの (time, pitch) を集める。"""
    keys: set[tuple[int, int]] = set()
    cats = range(NUM_CATEGORIES) if category is None else (int(category),)
    for patch in patches:
        tonal = patch.tonal_chw
        if tonal.ndim == 3 and tonal.shape[0] == NUM_CATEGORIES:
            pianoroll = tonal.transpose(1, 2, 0)
        else:
            pianoroll = tonal
        for cat in cats:
            keys |= sustain_origin_note_keys_from_channel(
                pianoroll[:, :, cat], patch.bar_index
            )
    return keys


def tonal_chw_to_tracks(
    tonal_chw: np.ndarray,
    bar_index: int,
    *,
    onset_segment_ticks: int = 0,
    velocity_map: np.ndarray | None = None,
    default_velocity: int = DEFAULT_VELOCITY,
) -> list[muspy.Track]:
    """(11, 128, 128) -> muspy tracks grouped by category."""
    if tonal_chw.ndim == 3 and tonal_chw.shape[0] == NUM_CATEGORIES:
        pianoroll = tonal_chw.transpose(1, 2, 0)
    else:
        pianoroll = tonal_chw

    tracks: list[muspy.Track] = []
    for category in range(NUM_CATEGORIES):
        channel_notes = _extract_notes_from_channel(
            pianoroll[:, :, category],
            bar_index,
            onset_segment_ticks=onset_segment_ticks,
            velocity_map=velocity_map,
            default_velocity=default_velocity,
        )
        if not channel_notes:
            continue
        track = muspy.Track(
            program=program_for_category(category),
            is_drum=False,
            name=f"category_{category}",
        )
        track.extend(channel_notes)
        tracks.append(track)

    return tracks


def drum_chw_to_track(
    drum_chw: np.ndarray,
    bar_index: int,
    *,
    onset_segment_ticks: int = 0,
    velocity_map: np.ndarray | None = None,
) -> muspy.Track | None:
    if drum_chw.ndim == 3:
        channel = drum_chw[0]
    else:
        channel = drum_chw

    notes = _extract_notes_from_channel(
        channel,
        bar_index,
        onset_segment_ticks=onset_segment_ticks,
        velocity_map=velocity_map,
    )
    if not notes:
        return None

    track = muspy.Track(program=0, is_drum=True, name="drums")
    track.extend(notes)
    return track


def patches_to_music(
    patches: list[MidiPatch],
    *,
    from_normalized: bool = False,
    onset_segment_ticks: int = 0,
    default_velocity: int = DEFAULT_VELOCITY,
) -> muspy.Music:
    track_map: dict[int, muspy.Track] = {}
    drum_track: muspy.Track | None = None

    for patch in patches:
        tonal = patch.tonal_chw
        drum = patch.drum_chw
        if from_normalized:
            tonal = denormalize_pianoroll(tonal)
            drum = denormalize_pianoroll(drum)

        for track in tonal_chw_to_tracks(
            tonal,
            patch.bar_index,
            onset_segment_ticks=onset_segment_ticks,
            velocity_map=getattr(patch, "velocity", None),
            default_velocity=default_velocity,
        ):
            key = track.program
            if key not in track_map:
                track_map[key] = muspy.Track(
                    program=track.program, is_drum=False, name=track.name
                )
            track_map[key].extend(track)

        drum_part = drum_chw_to_track(
            drum,
            patch.bar_index,
            onset_segment_ticks=onset_segment_ticks,
            velocity_map=getattr(patch, "velocity", None),
        )
        if drum_part is not None:
            if drum_track is None:
                drum_track = muspy.Track(program=0, is_drum=True, name="drums")
            drum_track.extend(drum_part)

    tracks = list(track_map.values())
    if drum_track is not None:
        tracks.append(drum_track)

    return muspy.Music(resolution=DEFAULT_RESOLUTION, tracks=tracks)


def save_music(music: muspy.Music, output_path: str | Path) -> None:
    muspy.write_midi(output_path, music)


if __name__ == "__main__":
    from util.midi_to_patch import midi_to_patches

    script_dir = Path(__file__).resolve().parent
    midi_path = script_dir / "midi" / "backing_marusa_C_bpm100_8bars_skeleton.mid"
    out_path = script_dir / "data" / "backing_skeleton_roundtrip.mid"

    patches = midi_to_patches(midi_path)
    music = patches_to_music(patches)
    save_music(music, out_path)
    print(f"往復変換 MIDI を保存しました: {out_path}")
    print(f"トラック数: {len(music.tracks)}")
