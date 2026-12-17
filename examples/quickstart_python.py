#!/usr/bin/env python3
"""SoundForge Python API Quickstart."""

import json
from soundforge import SoundForgeEngine, dispatch_tool_call


def main() -> None:
    engine = SoundForgeEngine(workspace_dir="./soundforge_output")

    # 1. Generate a single physical sword clash with 3D spatialization
    clash = dispatch_tool_call(
        "soundforge_generate_weapon_sound",
        {
            "action_type": "weapon_clash",
            "weapon_type": "longsword",
            "primary_material": "steel",
            "secondary_material": "iron",
            "velocity": 16.0,
            "sync_timestamp": 0.5,
            "direction": "left_to_right",
            "spatial_position": {"x": 0.4, "y": 0.2, "z": 1.8},
            "environment_type": "castle",
            "output_wav_path": "./soundforge_output/sword_clash.wav",
        },
        engine=engine,
    )
    print("Sword clash:", json.dumps(clash["audio_asset"], indent=2, ensure_ascii=False))

    # 2. Render a 5-dimension cinematic boss skill recipe (dragon_breath)
    recipe = dispatch_tool_call(
        "soundforge_render_cinematic_recipe",
        {
            "recipe_name": "dragon_breath",
            "output_master_wav": "./soundforge_output/dragon_breath.wav",
            "environment_type": "underground_cave",
            "hard_vacuum_ms": 75.0,
            "loudness_standard": "Game",
        },
        engine=engine,
    )
    print("Dragon breath LUFS:", recipe["mix_summary"]["loudness_metrics"]["integrated_lufs"])


if __name__ == "__main__":
    main()
