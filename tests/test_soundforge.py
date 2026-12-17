"""Automated test suite for SoundForge SFX Engine."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from soundforge import (
    OPUS_TOOLS_SCHEMA,
    SoundForgeEngine,
    dispatch_tool_call,
    get_allowed_options,
)


class TestSoundForgeCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="sf_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.engine = SoundForgeEngine(workspace_dir=str(self.tmp_dir))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_schema_and_options(self) -> None:
        self.assertEqual(len(OPUS_TOOLS_SCHEMA), 21)
        res = dispatch_tool_call("soundforge_list_options", {}, engine=self.engine)
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["scene_action_types"]), 32)
        self.assertEqual(len(res["weapon_types"]), 11)
        self.assertEqual(len(res["materials"]), 16)
        self.assertEqual(len(res["presets"]), 12)

    def test_validation_self_healing_error(self) -> None:
        res = dispatch_tool_call(
            "soundforge_generate_weapon_sound",
            {"action_type": "invalid_action", "sync_timestamp": 0.5},
            engine=self.engine,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["type"], "invalid_input")
        self.assertEqual(res["error"]["field"], "action_type")
        self.assertIn("weapon_clash", res["error"]["allowed_values"])

    def test_single_sfx_generation_and_wav_header(self) -> None:
        out_wav = self.tmp_dir / "clash.wav"
        res = dispatch_tool_call(
            "soundforge_generate_weapon_sound",
            {
                "action_type": "weapon_clash",
                "weapon_type": "longsword",
                "primary_material": "steel",
                "secondary_material": "iron",
                "velocity": 15.0,
                "sync_timestamp": 0.4,
                "output_wav_path": str(out_wav),
            },
            engine=self.engine,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(out_wav.is_file())
        with wave.open(str(out_wav), "rb") as wf:
            self.assertEqual(wf.getframerate(), 48000)
            self.assertEqual(wf.getnchannels(), 2)
            self.assertEqual(wf.getsampwidth(), 3)  # 24-bit PCM
            self.assertGreater(wf.getnframes(), 1000)

    def test_foley_explosion_and_energy_generation(self) -> None:
        foley = dispatch_tool_call(
            "soundforge_generate_foley",
            {"foley_type": "punch", "sync_timestamp": 0.3, "actor_mass_kg": 80},
            engine=self.engine,
        )
        self.assertTrue(foley["ok"])

        boom = dispatch_tool_call(
            "soundforge_generate_impact_and_explosion",
            {"mode": "explosion", "scale": "small", "sync_timestamp": 0.8},
            engine=self.engine,
        )
        self.assertTrue(boom["ok"])

        beam = dispatch_tool_call(
            "soundforge_generate_energy_fx",
            {"fx_type": "spatial_slash", "sync_timestamp": 1.2},
            engine=self.engine,
        )
        self.assertTrue(beam["ok"])

        master = self.tmp_dir / "session_master.wav"
        mixed = dispatch_tool_call(
            "soundforge_mix_and_export",
            {"output_master_wav": str(master), "loudness_standard": "Game"},
            engine=self.engine,
        )
        self.assertTrue(mixed["ok"])
        self.assertTrue(master.is_file())
        self.assertTrue(mixed["qa_and_repair"]["post_repair_qa"]["qa_passed"])

    def test_complete_scene_scoring_and_stems(self) -> None:
        master = self.tmp_dir / "battle_master.wav"
        res = dispatch_tool_call(
            "soundforge_score_complete_scene",
            {
                "actions": [
                    {"action_type": "draw_weapon", "contact_timestamp": 0.25, "velocity": 7.0},
                    {"action_type": "weapon_clash", "contact_timestamp": 0.9, "velocity": 16.0},
                    {"action_type": "land", "ground_material": "water", "contact_timestamp": 1.4, "velocity": 8.0},
                ],
                "scene_hint": {"environment_type": "castle", "ground_material": "stone_slab"},
                "preset": "Hollywood Action",
                "loudness_standard": "Film",
                "output_master_wav": str(master),
                "export_stems": True,
            },
            engine=self.engine,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(master.is_file())
        self.assertGreater(res["micro_layered_events_count"], 3)
        self.assertTrue(res["qa_and_repair"]["post_repair_qa"]["qa_passed"])
        self.assertGreater(len(res["export_summary"]["exported_stems"]), 0)

    def test_cinematic_recipe_and_bootstrap_vault(self) -> None:
        vault = dispatch_tool_call(
            "soundforge_bootstrap_vault_layout",
            {"base_dir": str(self.tmp_dir / "vault_root")},
            engine=self.engine,
        )
        self.assertTrue(vault["ok"])
        self.assertTrue(os.path.isdir(vault["sample_vault_dir"]))
        self.assertTrue(os.path.isdir(vault["ir_vault_dir"]))

        out_wav = self.tmp_dir / "dragon_breath.wav"
        recipe = dispatch_tool_call(
            "soundforge_render_cinematic_recipe",
            {
                "recipe_name": "dragon_breath",
                "output_master_wav": str(out_wav),
                "environment_type": "underground_cave",
                "hard_vacuum_ms": 75.0,
                "loudness_standard": "YouTube",
            },
            engine=self.engine,
        )
        self.assertTrue(recipe["ok"])
        self.assertTrue(out_wav.is_file())
        self.assertIn("falling_pebbles", ",".join(recipe["env_interactions_added"]))

    def test_reference_matching_and_prompt_builder(self) -> None:
        ref_wav = self.tmp_dir / "ref.wav"
        dispatch_tool_call(
            "soundforge_generate_weapon_sound",
            {"action_type": "parry", "sync_timestamp": 0.2, "output_wav_path": str(ref_wav)},
            engine=self.engine,
        )
        matched = dispatch_tool_call(
            "soundforge_match_reference_audio",
            {"wav_path": str(ref_wav)},
            engine=self.engine,
        )
        self.assertTrue(matched["ok"])
        self.assertIn("recommended_synthesis_params", matched)

        prompt = dispatch_tool_call(
            "soundforge_build_sound_prompt",
            {"visual_description": "Steel sword slashing through rain"},
            engine=self.engine,
        )
        self.assertTrue(prompt["ok"])
        self.assertIn("Text_To_Audio_Prompt", prompt)

    def test_cli_list_and_call(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, str(repo_root / "soundforge.py"), "call", "soundforge_list_options", "--compact"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["tool"], "soundforge_list_options")


if __name__ == "__main__":
    unittest.main()
