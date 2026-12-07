"""MIDI program / ViTex category の対応（方針 B: ギターは category 3）。"""

from __future__ import annotations

import muspy

# GM: Acoustic Guitar (steel) / Electric clean / overdrive / distortion
GUITAR_ACOUSTIC_STEEL = 25
GUITAR_PROGRAM = 27
GUITAR_OVERDRIVE_PROGRAM = 29
GUITAR_DISTORTION_PROGRAM = 30

GUITAR_PROGRAM_NAMES: dict[int, str] = {
    25: "Acoustic Guitar (steel)",
    27: "Electric Guitar (clean)",
    29: "Overdriven Guitar",
    30: "Distortion Guitar",
}


def guitar_program_for_energy(energy: str) -> int:
    """曲 energy → ギター GM program（ゆったり=アコギ、速い=歪み）。"""
    e = str(energy or "mid").strip().lower()
    if e == "low":
        return GUITAR_ACOUSTIC_STEEL
    if e == "high":
        return GUITAR_OVERDRIVE_PROGRAM
    return GUITAR_PROGRAM

# ギター音域フィルタ（推論後）。E2〜高音弦22フレット付近
GUITAR_PITCH_MIN = 40
GUITAR_PITCH_MAX = 86

# GM Electric Bass (finger) → program // 8 == 4
BASS_PROGRAM = 33

# パッチ category → DAW 再生用の代表 program（未指定は category * 8）
CATEGORY_DEFAULT_PROGRAM: dict[int, int] = {
    3: GUITAR_PROGRAM,
    4: BASS_PROGRAM,
}


def guitar_track_name(program: int) -> str:
    return GUITAR_PROGRAM_NAMES.get(program, f"Guitar (program {program})")


def program_for_category(category: int) -> int:
    return CATEGORY_DEFAULT_PROGRAM.get(category, category * 8)


def remap_tonal_program(music: muspy.Music, program: int = GUITAR_PROGRAM) -> muspy.Music:
    """非ドラムトラックの program を統一する（Guitar-TECHS 用）。"""
    for track in music.tracks:
        if not track.is_drum:
            track.program = program
    return music
