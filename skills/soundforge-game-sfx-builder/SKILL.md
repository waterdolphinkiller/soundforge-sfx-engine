---
name: soundforge-game-sfx-builder
description: Generate game-ready UI 7-piece kits, door mechanics, and Round-Robin footstep one-shot packs with <5ms zero-crossing trim and sound_bank_manifest.json using SoundForge.
---

# SoundForge Game SFX Builder

Use this skill when a user asks to create production-ready game sound effects (UI kits, doors, footsteps, or batch game audio packs) for Unity, Unreal Engine, Godot, or Web games.

## Workflow

1. **Discover valid parameters first** (if unsure about surfaces or styles):
   ```bash
   python soundforge.py call soundforge_list_options
   ```
2. **Choose the right entry point**:
   - **Batch natural-language requests** (mixed UI + doors + footsteps + manifest): use `soundforge_auto_game_sfx`.
   - **Cohesive 7-piece UI kit only** (`hover`, `click`, `confirm`, `cancel`, `panel_open`, `panel_close`, `error`): use `soundforge_render_ui_sound_kit` with `style` in `minimal_glass_wood | scifi_tactile | fantasy_parchment`.
   - **Door mechanics** (`open`, `close`, `creak`; `wood` or `heavy`): use `soundforge_render_door_sfx`.
   - **Continuous real-foley footstep sequences** (`snow`, `gravel`, `wood_floor`, `puddle`): use `soundforge_render_real_footsteps`.
3. **Write a JSON request file** (avoid shell quote escaping issues, especially on Windows PowerShell) and invoke CLI:
   ```bash
   python soundforge.py call soundforge_auto_game_sfx --input-file examples/game_sfx_batch_request.json
   ```
4. **Verify game-ready guardrails** in the returned JSON:
   - `lead_silence_ms <= 5.0` (ensures snappy zero-latency trigger feel in game engines)
   - `clipping_samples == 0`
   - `sound_bank_manifest.json` created with `round_robin` and `pitch_range` metadata.

## Notes
- `soundforge_auto_game_sfx`, `soundforge_render_ui_sound_kit`, `soundforge_render_door_sfx`, and `soundforge_render_real_footsteps` fetch CC0/open real recordings on first run (requires internet + `ffmpeg` for `.mp3`/`.ogg` transcoding) and cache them as 48kHz WAV inside `real_sample_vault/`.
- In offline environments without cached samples, fall back to `soundforge_generate_foley` / `soundforge_generate_weapon_sound` (100% offline physical DSP).
