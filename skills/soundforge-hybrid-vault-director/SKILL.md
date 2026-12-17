---
name: soundforge-hybrid-vault-director
description: Set up real WAV foley and IR vaults, layer real recordings with pitch/stretch/reverse/sweep DSP, ingest external AI stems, and render 5-dimension cinematic boss recipes.
---

# SoundForge Hybrid Vault Director

Use this skill when the user wants film/AAA-grade sound design by combining real WAV recordings, real impulse responses (IR), optional AI stems (ElevenLabs / Webhook), and physical fallback DSP.

## 3-Tier Source Routing Priority
1. **Tier 1A (`layers`)**: Explicit multi-layer real WAV recipes (`pitch_semitones`, `time_stretch`, `reverse`, `sweep_start_hz`/`sweep_end_hz`, `saturation_drive`).
2. **Tier 1B (`ai_stem`)**: External AI stems (`local_wav`, `elevenlabs`, `http_webhook`) with SHA-256 prompt caching.
3. **Tier 2 (`sample_vault_dir`)**: Automatic matching of local WAVs by action type or slot keywords.
4. **Tier 3 (Procedural Fallback)**: Zero-dependency physical acoustics synthesis when no local WAV matches.

## Workflow

1. **Bootstrap the local vault skeleton**:
   ```bash
   python soundforge.py call soundforge_bootstrap_vault_layout --input '{"base_dir": "./my_audio_vault"}'
   ```
2. **Inspect existing user WAV assets** (to get durations, spectral centroids, and paths):
   ```bash
   python soundforge.py call soundforge_inspect_sample_vault --input '{"vault_dir": "./my_audio_vault/real_sample_vault"}'
   ```
3. **Render a built-in 5-dimension boss recipe** (auto-uses vault WAVs + real IR if present, seamlessly falls back to organic procedural stems otherwise):
   ```bash
   python soundforge.py call soundforge_render_cinematic_recipe --input-file examples/dragon_breath_recipe.json
   ```
4. **Or build a custom multi-layer SFX** via `soundforge_load_and_layer_samples` (supports `reverse: true` for pre-impact suction, `pitch_mode: "resample"` for heavyweight down-pitching, and `sweep_curve: "bell"` for fly-by sweeps).
