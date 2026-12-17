---
name: soundforge-audio-qa-engineer
description: Analyze reference WAV acoustic signatures (zero waveform cloning), audit multi-track timelines against 14 SoundQA checks, and auto-repair clipping or boundary pops.
---

# SoundForge Audio QA & Reference Engineer

Use this skill when the user wants to match the acoustic character of a reference WAV (copyright-safe parameter inversion) or run automated QA checks on a SoundForge session.

## Workflow

1. **Invert synthesis parameters from a reference WAV** (extracts duration, spectral centroid, crest factor, and 1D Wasserstein optimal-transport material match without cloning waveforms):
   ```bash
   python soundforge.py call soundforge_match_reference_audio --input '{"wav_path": "./ref_clash.wav"}'
   ```
2. **Convert visual descriptions to structured sound design sheets & Text-to-Audio prompts**:
   ```bash
   python soundforge.py call soundforge_build_sound_prompt --input '{"visual_description": "Heavy steel greatsword slashing left to right inside a stone castle", "action_type": "heavy_chop", "weapon_type": "greatsword", "velocity": 16}'
   ```
3. **Run 14-point SoundQA & hot-repair** (within an active Python host session after `soundforge_generate_*` calls):
   - Call `soundforge_validate_and_repair_timeline` with `{"auto_repair": true}`.
   - Checks covered: missing buffer, peak clipping (`>= 0.998`), excessive silence, boundary pop, abnormal duration, repetitive waveform hash, sync offset (`> half frame`), inaudible events (`-30 dB` below loudest), LUFS target deviation, true-peak ceiling violation, and dull high-frequency spectrum (`>4kHz`).
