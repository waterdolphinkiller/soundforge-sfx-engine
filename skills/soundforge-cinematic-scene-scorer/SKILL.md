---
name: soundforge-cinematic-scene-scorer
description: Score complete action, martial arts, fantasy, or sci-fi video scenes with frame-accurate multi-track SFX, 3D binaural spatialization, loudness mastering, and SoundQA auto-repair.
---

# SoundForge Cinematic Scene Scorer

Use this skill when the user provides a storyboard, shot list, timestamped action script, or battle sequence and needs a synchronized stereo Master WAV plus optional per-track Stems.

## Workflow

1. **Translate visual beats into structured `actions`**:
   - Map each beat to one of the 32 `action_type` values (`draw_weapon`, `swing`, `slash`, `heavy_chop`, `weapon_clash`, `arrow_release`, `sprint`, `land`, `punch`, `kick`, `explosion`, `energy_charge`, `spatial_slash`, etc.).
   - Set exact `contact_timestamp` in seconds (aligning to the impact/contact frame) and camera-relative `spatial_position` (`x` left-/right+, `y` down-/up+, `z` depth in meters).
   - Enable `decompose_action_phases: true` so major weapon clashes automatically expand into anticipation cloth rustle (-140ms) -> acceleration whoosh (-55ms) -> contact modal ring (0ms) -> 6-layer cinematic impact.
2. **Match preset and loudness standard to delivery target**:
   - YouTube / Bilibili / Streaming: `loudness_standard: "YouTube"` (`-14 LUFS / -1 dBTP`)
   - Game cutscenes: `loudness_standard: "Game"` (`-18 LUFS / -1 dBTP`)
   - Cinema / Trailer: `loudness_standard: "Film"` (`-24 LUFS / -2 dBTP`)
3. **Execute one-shot scene scoring**:
   ```bash
   python soundforge.py call soundforge_score_complete_scene --input-file scene.json
   ```
4. **Audit the JSON response**:
   - Confirm `qa_and_repair.post_repair_qa.qa_passed == true`.
   - Check `mix_summary.loudness_metrics.integrated_lufs` and `true_peak_dbfs`.
   - Report the generated `master_wav_path` and `exported_stems`.
