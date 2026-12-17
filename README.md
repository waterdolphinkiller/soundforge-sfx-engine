# SoundForge SFX Engine

![Python 3.10+](assets/badge-python.svg)
![21 AI Tool Schemas](assets/badge-tools.svg)
![48kHz / 24-bit WAV](assets/badge-audio.svg)
![MIT License](assets/badge-license.svg)

**[中文文档 (README_CN.md)](README_CN.md)** · **[Standalone Agent Skills](skills/)** · **[Examples](examples/)**

**SoundForge** is a local-first, hybrid **game and cinematic sound effects (SFX) generation, 3D spatialization, frame-accurate multi-track mixing, and ITU-R BS.1770-4 mastering engine** built for **indie game developers, audio designers, and AI coding agents (Claude Code, Cursor, Codex, Gemini, OpenAI Tool Use)**. It combines physical acoustics synthesis, real CC0 microphone recordings, optional external AI stems, real impulse response (IR) convolution, and 21 structured JSON-schema tools into a single Python package.

| Capability | SoundForge (Local Hybrid) | Paid SFX Libraries | Cloud AI Audio SaaS | Manual DAW Workflow |
| :--- | :--- | :--- | :--- | :--- |
| **Execution & Cost** | 100% local Python, MIT, zero per-clip fees | Paid subscription / per-pack licensing | Per-generation credits + cloud latency | DAW + plugin suite + manual hours |
| **Game-Ready Output** | `<5ms` zero-crossing trim, Round-Robin packs, `sound_bank_manifest.json` | Raw long files requiring manual slicing | Unsynced mono/stereo clips | Manual edit & export |
| **3D Space & Sync** | 3D coordinates, ITD/HRTF, Doppler, BTM diffraction, real IR, 24–120fps sync | Dry/baked stereo only | No frame sync or 3D trajectory | Manual automation |
| **AI Agent Integration** | Native 21-tool JSON Schema + CLI + self-healing `ToolInputError` | None | Web UI / API only | None |

---

**Live Interactive Acoustic Console & Docs:** [https://waterdolphinkiller.github.io/soundforge-sfx-engine/](https://waterdolphinkiller.github.io/soundforge-sfx-engine/)

## Core Features

### 1. 3-Tier Hybrid Source Architecture
SoundForge never forces you to choose between pure synthesis and real recordings. Every scene or sound event resolves through a deterministic 3-tier priority chain:
- **Tier 1A — Explicit Multi-Layer Real WAV Recipes (`layers`)**: Load one or more local WAV files and apply millisecond offsets, pitch shifting (`resample` for heavyweight down-pitching or `phase_vocoder` for duration-preserving pitch), time stretching, reversal (`reverse: true` for pre-impact suction), EQ, dynamic low-pass sweeps (`exp` / `bell`), tube saturation, transient shaping, and multiband glue compression.
- **Tier 1B — External AI Stems (`ai_stem`)**: Plug in `elevenlabs`, `http_webhook`, or `local_wav` dry stems with automatic SHA-256 prompt caching and automatic fallback if offline.
- **Tier 2 — Local Sample Vault Auto-Matching (`sample_vault_dir`)**: Automatically matches real WAVs in your vault folder by action name or slot keywords (e.g., `fire_ignition`, `beast_growl`, `fire_jet_roar`, `fire_crackle`, `falling_pebbles`), with automatic pitch jitter to prevent machine-gun repetition.
- **Tier 3 — Zero-Dependency Physical Acoustics Fallback**: When no local WAV is present, seamlessly synthesizes realistic audio offline using computational acoustics models.

### 2. Physical & Mathematical Acoustics Core
- **Weapons (`WeaponSoundEngine`)**: Supports 13 weapon actions (`draw_weapon`, `sheathe_weapon`, `swing`, `slash`, `heavy_chop`, `thrust`, `parry`, `weapon_clash`, `weapon_spin`, `weapon_drop`, `bow_draw`, `arrow_release`, `throw_object`) across 11 weapon types (`longsword` to `warhammer`, `bow`, `magic_weapon`, `scifi_weapon`). Models Euler-Bernoulli / Timoshenko beam dispersion chirp, twin-mode metallic beating, Hertzian / Hunt-Crossley nonlinear contact stiffness, stick-slip friction for blade draws and bow creaks, and FW-H aeroacoustic whooshes.
- **Biomechanical Footsteps & Foley (`FootstepEngine`, `ClothSoundEngine`, `BodyImpactEngine`)**:
  - 3-stage gait model (**Heel Strike → Midfoot Weight Transfer → Toe-Off Scuff**) across 10 surfaces (`stone_slab`, `wood_floor`, `grass`, `sand`, `snow`, `water`, `metal_floor`, `mud`, `tile`, `gravel`), including Prosperetti-Minnaert water bubble resonance and Weibull-Poisson granular crunch.
  - Cloth/leather weave friction, optional armor trim clinks, and dedicated body combat impacts (`punch`, `kick`, `body_impact`, `object_fall`) with skin/leather slap transients and 85–145Hz thoracic cavity resonance.
- **6-Layer Cinematic Impacts & Friedlander Explosions (`ImpactCore`, `ExplosionEngine`, `EnergySoundEngine`)**:
  - 6 independently weighted impact layers: Hertzian Transient, Body, Sub-Harmonic Drop, Material Debris, Dispersive Modal Resonance, and Pre-Impact Reverse Suction + Shockwave.
  - 6-stage explosions using Friedlander blast overpressure curves, Burgers nonlinear shock steepening, seismic ground pre-rumble, debris collapse, and distant rolling tails.
  - FM plasma & harmonic shimmer synthesis for `energy_charge`, `energy_release`, `energy_beam`, and `spatial_slash`.

### 3. Game-Ready Real Foley, UI 7-Piece Kits & Round-Robin Packs
- **Open-License Real Foley Fetcher (`OpenRealFoleyFetcher`)**: Fetches verified CC0 / Wikimedia Commons / Kenney real microphone recordings (`snow`, `gravel`, `wood_floor`, `puddle`, `concrete`, `carpet`, `door`, `ui_kit`, or free-form Wikimedia audio search) and transcodes/caches them as 48kHz stereo WAVs.
- **Unified Natural-Language Game SFX Router (`soundforge_auto_game_sfx`)**: Pass a list of Chinese or English game audio requests (e.g., `"整套游戏UI按钮与面板音效"`, `"木门打开"`, `"碎石路单步变体"`). SoundForge routes each item, applies `<5ms` zero-crossing lead trimming, runs SNR gating if needed, slices continuous field recordings into Round-Robin one-shot packs, and exports `sound_bank_manifest.json` ready for Unity, Unreal, or Godot.
- **Cohesive 7-Piece UI Sound Kit**: Generates matching `hover`, `click`, `confirm`, `cancel`, `panel_open`, `panel_close`, and `error` cues in 3 tactile families (`minimal_glass_wood`, `scifi_tactile`, `fantasy_parchment`).
- **5-Dimension Cinematic Boss Recipes (`soundforge_render_cinematic_recipe`)**: One-shot `dragon_breath` and `fire_breath` recipes combining reverse inhale sweep, hard-vacuum silence drop, multi-layered blast, bell-curve flame torrent, embers tail, and automatic `-16dB` cave falling-pebbles environmental interaction.

### 4. 3D Spatial Acoustics & Real IR Convolution
- Camera-relative 3D coordinates `(x, y, z)`, equal-power dynamic panning (`left_to_right`, `right_to_left`, `center`), fractional-delay binaural ITD, and frequency-dependent head shadowing (up to `-7.5 dB` high-shelf on the far ear).
- ISO 9613 atmospheric high-frequency air absorption, near-field proximity effect, optional physical speed-of-sound propagation delay (`d / 343 m/s`), Doppler pitch shift, and Biot-Tolstoy-Medwin (BTM) edge diffraction for occluded sources.
- 10 acoustic environments (`small_room`, `large_hall`, `castle`, `underground_cave`, `forest`, `valley`, `city_street`, `open_battlefield`, `tunnel`, `metal_space`) plus automatic **real IR WAV convolution** via `ir_vault_dir` or `custom_ir_wav`.

### 5. Frame-Accurate Sync, 11-Track Mixing, Mastering & SoundQA
- **8-Phase Micro-Timing Expansion**: Automatically expands heavy clashes or arrow releases into multi-stage event clusters (anticipation cloth rustle → acceleration whoosh → contact modal ring → impact).
- **11-Track Mixer & Sound Director**: Routes into 11 stems (Dialogue, Footstep, Weapon, Cloth, Impact, Explosion, Magic, Environment, Ambience, Music, Cinematic FX) with spectral sidechain ducking and pre-impact acoustic vacuum windows.
- **Studio AAA Mastering**: `<120Hz` mono sub locking + `>800Hz` M/S stereo widening, 3-band compression, asymmetric analog saturation, dual-envelope transient shaper, and **ITU-R BS.1770-4** integrated LUFS + 4x oversampled True Peak limiting (`YouTube`, `Streaming`, `Film`, `Game`, `Broadcast`).
- **14-Point SoundQA & Auto-Repair**: Checks missing buffers, clipping, silence, boundary pops, abnormal duration, identical waveform hashes, half-frame sync errors, inaudible events (`-30 dB` below loudest), LUFS deviation, true-peak violations, and dull high-frequency spectra, with automatic hot-repair.

---

## Installation

```bash
git clone https://github.com/waterdolphinkiller/soundforge-sfx-engine.git
cd soundforge-sfx-engine
pip install -e .
```

Optional dependencies:
- **FFmpeg** (in system `PATH`): Required only when fetching/transcoding `.mp3`/`.ogg` recordings via `OpenRealFoleyFetcher`. Offline physical synthesis and `.wav` layering work with zero external binaries.
- **OpenCV** (`pip install -e ".[vision]"`): Optional optical-flow scene and motion detection on video files.

---

## Quick Start

### 1. Command Line Interface (CLI)
Every CLI invocation outputs clean JSON to `stdout` (logs go to `stderr`), making it ideal for shell scripts and AI agents:

```bash
# List all 21 callable tools
soundforge list

# Inspect every supported enum, material, weapon, preset, and numeric range
soundforge call soundforge_list_options

# Run the built-in 7-action castle battle self-test (writes Master WAV + Stems)
soundforge self-test --output-dir ./soundforge_output

# Score a complete battle scene from a JSON file
soundforge call soundforge_score_complete_scene --input-file examples/battle_scene_request.json

# Render the 5-dimension Dragon Breath cinematic recipe
soundforge call soundforge_render_cinematic_recipe --input-file examples/dragon_breath_recipe.json

# Generate a game-ready UI + Doors + Round-Robin Footsteps pack + manifest
soundforge call soundforge_auto_game_sfx --input-file examples/game_sfx_batch_request.json
```

> You can also run `python soundforge.py ...` or `python -m soundforge ...` without installing.

### 2. Python API & AI Agent Tool Use

```python
from soundforge import OPUS_TOOLS_SCHEMA, SoundForgeEngine, dispatch_tool_call

# Pass OPUS_TOOLS_SCHEMA directly to Claude / OpenAI / Gemini tool definitions
print(f"Loaded {len(OPUS_TOOLS_SCHEMA)} SoundForge tools")

engine = SoundForgeEngine(workspace_dir="./soundforge_output")
result = dispatch_tool_call(
    "soundforge_generate_weapon_sound",
    {
        "action_type": "weapon_clash",
        "weapon_type": "longsword",
        "primary_material": "steel",
        "secondary_material": "iron",
        "velocity": 16.0,
        "sync_timestamp": 0.5,
        "environment_type": "castle",
        "output_wav_path": "./soundforge_output/clash.wav",
    },
    engine=engine,
)
print(result["ok"], result["audio_asset"]["file_path"])
```

---

## Complete Tool Reference (21 Tools)

| # | Tool Name | Purpose | Required Inputs |
| :-: | :--- | :--- | :--- |
| 1 | `soundforge_generate_weapon_sound` | Physical synthesis for 13 weapon actions & 11 weapon types | `action_type`, `sync_timestamp` |
| 2 | `soundforge_generate_foley` | 3-stage footsteps, cloth/leather rustle, punches, kicks, body falls | `foley_type`, `sync_timestamp` |
| 3 | `soundforge_generate_impact_and_explosion` | 6-layer cinematic impacts & 6-stage Friedlander explosions | `mode`, `sync_timestamp` |
| 4 | `soundforge_generate_energy_fx` | FM plasma & shimmer (`energy_charge`, `energy_release`, `energy_beam`, `spatial_slash`) | `fx_type`, `sync_timestamp` |
| 5 | `soundforge_score_complete_scene` | One-shot multi-track scene scoring, 3D spatialization, mixing, QA & export | `actions` |
| 6 | `soundforge_auto_game_sfx` | Natural-language game SFX router (UI + doors + Round-Robin footsteps + manifest) | `requests`, `output_dir` |
| 7 | `soundforge_render_ui_sound_kit` | Cohesive 7-piece tactile UI kit (`<5ms` trim) | `output_dir` |
| 8 | `soundforge_render_door_sfx` | Real-recording wood/heavy door open, close, and creak | `output_wav` |
| 9 | `soundforge_fetch_open_real_foley` | Fetch & cache CC0 / Wikimedia real microphone recordings as 48kHz WAV | `slot_or_query` |
| 10 | `soundforge_render_real_footsteps` | 100% real-recording footsteps (`snow`, `gravel`, `wood_floor`, `puddle`) | `surface`, `output_wav` |
| 11 | `soundforge_render_cinematic_recipe` | One-shot 5-dimension boss recipes (`dragon_breath`, `fire_breath`) | `recipe_name`, `output_master_wav` |
| 12 | `soundforge_bootstrap_vault_layout` | Create standard `real_sample_vault/` + `real_ir_vault/` folder skeleton | `base_dir` |
| 13 | `soundforge_inspect_sample_vault` | Scan local WAV vault (durations, spectral centroids, paths) | `vault_dir` |
| 14 | `soundforge_load_and_layer_samples` | Multi-layer real WAV DSP (pitch, stretch, reverse, sweep, saturation) | `event_type`, `sync_timestamp`, `layers` |
| 15 | `soundforge_ingest_ai_stem` | Ingest `local_wav`, `elevenlabs`, or `http_webhook` AI stems with caching | `event_type`, `provider`, `sync_timestamp` |
| 16 | `soundforge_build_sound_prompt` | Convert visual descriptions into structured SFX specs & Text-to-Audio prompts | `visual_description` |
| 17 | `soundforge_match_reference_audio` | Copyright-safe 1D Wasserstein spectral analysis & parameter inversion | `wav_path` |
| 18 | `soundforge_validate_and_repair_timeline` | Run 14-point SoundQA and auto-repair clipping/boundary pops | *(none)* |
| 19 | `soundforge_mix_and_export` | Synchronize, mix, QA-repair, and export an active in-process session | `output_master_wav` |
| 20 | `soundforge_list_options` | Return all valid enums, presets, and numeric bounds | *(none)* |
| 21 | `soundforge_reset_session` | Clear accumulated events, stems, and master buffer | *(none)* |

---

## Specialized Agent Skills (Copy-Paste Ready)

The repository includes 4 dedicated **Agent Skills** under [`skills/`](skills/) so Claude Code, Cursor, Codex, or Gemini agents know exactly how to operate SoundForge without hallucinating parameters. You can copy any folder in `skills/` directly into `.claude/skills/` or paste the blocks below into your agent instructions.

### Skill 1: `soundforge-game-sfx-builder` (Game UI, Doors & Round-Robin Footsteps)

```markdown
---
name: soundforge-game-sfx-builder
description: Generate game-ready UI 7-piece kits, door mechanics, and Round-Robin footstep one-shot packs with <5ms zero-crossing trim and sound_bank_manifest.json using SoundForge.
---

When the user asks for game sound effects (UI buttons/panels, doors, footsteps, or a batch SFX pack):
1. Write a JSON file and run:
   `soundforge call soundforge_auto_game_sfx --input-file <req.json>`
   - For UI-only requests, use `soundforge_render_ui_sound_kit` with `style` in `minimal_glass_wood | scifi_tactile | fantasy_parchment`.
   - For doors only, use `soundforge_render_door_sfx` (`action`: `open|close|creak`, `material`: `wood|heavy`).
   - For single-step Round-Robin game engine packs, include "单步变体" or "oneshot" in the request string.
2. Verify in the JSON output:
   - `lead_silence_ms <= 5.0`
   - `clipping_samples == 0`
   - `sound_bank_manifest.json` exists and lists all generated WAVs with `round_robin` and `pitch_range`.
3. If offline (no internet/ffmpeg to fetch CC0 real foley), fall back to `soundforge_generate_foley` and `soundforge_generate_weapon_sound`.
```

### Skill 2: `soundforge-cinematic-scene-scorer` (Action / Battle Scene Multi-Track Scoring)

```markdown
---
name: soundforge-cinematic-scene-scorer
description: Score complete action, martial arts, fantasy, or sci-fi video scenes with frame-accurate multi-track SFX, 3D binaural spatialization, loudness mastering, and SoundQA auto-repair.
---

When the user provides a shot list, storyboard, or battle sequence to score:
1. Run `soundforge call soundforge_list_options --compact` if you need to check valid `action_type`, `material`, `environment_type`, or `preset` enums.
2. Convert every visual beat into an `actions` item with `action_type`, exact `contact_timestamp` (seconds), `velocity` (m/s), materials, and camera-relative `spatial_position` (`x` left-/right+, `y` down-/up+, `z` depth in meters).
3. Pick `loudness_standard` by delivery target: `YouTube` (-14 LUFS), `Game` (-18 LUFS), or `Film` (-24 LUFS). Set `decompose_action_phases: true` for rich multi-stage combat layers.
4. Execute in one shot:
   `soundforge call soundforge_score_complete_scene --input-file <scene.json>`
5. Verify `qa_and_repair.post_repair_qa.qa_passed == true` and report the Master WAV, exported Stems, and measured LUFS / True Peak.
```

### Skill 3: `soundforge-hybrid-vault-director` (Real WAV Layering, Custom IR & Boss Recipes)

```markdown
---
name: soundforge-hybrid-vault-director
description: Set up real WAV foley and IR vaults, layer real recordings with pitch/stretch/reverse/sweep DSP, ingest external AI stems, and render 5-dimension cinematic boss recipes.
---

When the user wants AAA/film-grade layered sound design using real WAV samples, real IRs, or AI stems:
1. Bootstrap a local vault if none exists:
   `soundforge call soundforge_bootstrap_vault_layout --input '{"base_dir": "./my_vault"}'`
2. Inspect existing user WAVs first via `soundforge_inspect_sample_vault` to get exact file paths and spectral centroids.
3. For layered custom SFX, call `soundforge_load_and_layer_samples` using:
   - `reverse: true` for pre-impact reverse suction
   - `pitch_semitones: -7` to `-9` with `pitch_mode: "resample"` for heavyweight sub-layering
   - `sweep_start_hz` / `sweep_end_hz` with `sweep_curve: "bell"` for fly-by sweeps
4. For instant boss-level fire/dragon roars, call `soundforge_render_cinematic_recipe` (`dragon_breath` or `fire_breath`) with `hard_vacuum_ms: 75` and `enable_env_interactions: true`.
```

### Skill 4: `soundforge-audio-qa-engineer` (Reference Matching & 14-Point SoundQA)

```markdown
---
name: soundforge-audio-qa-engineer
description: Analyze reference WAV acoustic signatures (zero waveform cloning), audit multi-track timelines against 14 SoundQA checks, and auto-repair clipping or boundary pops.
---

When the user wants to match the feel of a reference WAV or audit audio quality:
1. Run `soundforge call soundforge_match_reference_audio --input '{"wav_path": "<path.wav>"}'` to extract spectral centroid, crest factor, and 1D Wasserstein material recommendations (100% copyright-safe, zero waveform cloning).
2. Use `soundforge_build_sound_prompt` to generate structured sound design specs and Text-to-Audio prompts from plain scene descriptions.
3. In Python host sessions, always run `soundforge_validate_and_repair_timeline` (`{"auto_repair": true}`) before final export.
```

---

## Project Structure

```text
soundforge-sfx-engine/
├── README.md                              # English documentation + embedded Agent Skills
├── README_CN.md                           # Full Chinese documentation + embedded Agent Skills
├── LICENSE                                # MIT License
├── pyproject.toml                         # Packaging & `soundforge` CLI entry point
├── requirements.txt                       # Core Python dependencies
├── soundforge.py                          # Root CLI launcher
├── soundforge/
│   ├── __init__.py                        # Public API exports
│   ├── __main__.py                        # `python -m soundforge` support
│   └── engine.py                          # Full SoundForge v4.5 engine
├── skills/                                # Standalone installable Agent Skills
│   ├── soundforge-game-sfx-builder/SKILL.md
│   ├── soundforge-cinematic-scene-scorer/SKILL.md
│   ├── soundforge-hybrid-vault-director/SKILL.md
│   └── soundforge-audio-qa-engineer/SKILL.md
├── examples/                              # Ready-to-run JSON requests & Python quickstart
├── tests/                                 # Automated unittest/pytest suite
├── assets/                                # Self-hosted local SVG badges
└── .github/workflows/ci.yml               # GitHub Actions CI (Python 3.10–3.12)
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
