#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_checkpoint_hashes.py
=============================================================================
Level 1 Cryptographic Integrity Audit: Verifies exact SHA-256 checksums of
frozen model checkpoints, canonical per-clip prediction artifacts, and frozen
v3 evaluation scripts so peer reviewers can confirm raw inputs are untampered.
=============================================================================
"""

import hashlib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_SHA256 = {
    # Frozen model checkpoints
    "experiments/checkpoints_fact_selection/best_dec_vcgat_v2.pt": "01f3b3742d5e55a296c3d99c784244c66ecb32a0870ad1d3f7b0773745f36633",
    "experiments/checkpoints_fact_selection/best_cross_attention.pt": "e243799dad2701d0821bd18fd63254013df255127a4a0a51ce1c7d5b31476fa8",
    "experiments/checkpoints_fact_selection/best_dec_vcgat_v2_full_horn.pt": "b8ddb441a1d1ec3be6e0b83090781058493159ae4d3ab44c8f0c8828dd31f54a",
    "experiments/features/best_decoupled_ranking_vcgat.pt": "cf19893f3b8f5a57960e22ea49d6e32b8a604d81c3c69433db3d969a1535930e",
    "experiments/checkpoints_caption/qwen25_3b_certainty_lora/adapter_model.safetensors": "70d0c2083d287e82df493ea74dfd2013e63a43a580713fb19c953f50dfa81dfc",
    # Raw prediction files & gold/manifest inputs
    "experiments/phase1/hanoi/captions.jsonl": "9ed54425784e835138c7b3c2f30ab3f2326dfcda87a342e031c035db4a298755",
    "experiments/phase1/hcmc/captions.jsonl": "b389b3caf63445c2401429773bbba0a3be1351eae302733e922088e7705d4354",
    "experiments/phase1/config/hanoi_manifest.jsonl": "33f845ae8eab006214884419f976fd77f15bd86ace73e7413de8a2d3d2b498a9",
    "experiments/phase1/config/hcmc_manifest.jsonl": "3ed7c83e4c265b1c34c16423ffff1d08a28bf09ede8a6c96c4ca5fa312b2f3ad",
    "experiments/phase1/hanoi/evidence.jsonl": "bfe15e87e893f1c9e0fe8c4a2fdf2bf426c6765d7c9d44417812fffe632c9fb5",
    "experiments/phase1/hcmc/evidence.jsonl": "e45c288aedac67b1f44ca99ab1e619c17fcf5643b9cc6c8b9e786b83c3317f99",
    "data/caption_dataset/test_500_balanced_all_models_captions_scientific_vcgat.json": "83e541222f7b6bb2d71a0a266d644a70bc63c82ae3875100e91456ecd049dbab",
    "scene_conditioned_gold/outputs/fgold_test_800_clips.json": "61479650ec61ffe6d971b9c0c4f0fdfd9910c6dcc9177b2ada2cd73b970ad3ca",
    "table22_per_clip_metrics.csv": "bcb176dd01c73c1bb62b4929e6146dfdc2ed2049e3ab66256557d7cfa0cfeccf",
    "audit_artifacts_reconciliation/raw_candidate_predictions_hanoi500.csv": "de4a471a987f5ae7b3df3fcbbbf6c2a3dd3aa82d1bc72d9ff92e53dc0f16b6b5",
    "research/theory_A/results/task3_a4_captions.json": "c45f40fa38b10f5eaa1db4a2ab30340e79c8b0e3de316fb782e8e6cdd43033d4",
    "research/theory_C/results/commitment_intervention_per_clip.csv": "8e3aeb2e0b6dcb193347057297a775e240e10311f0ced0de145386a26572413e",
    "results/X3_extended_conditioning_and_wmc_details.json": "b1216750d076b5e9472a1731934892a15740ab4ca744df60e2a9536b65072693",
    # Frozen evaluators
    "experiments/audit/run_dual_eval_audit_and_export.py": "60cc2d413f9b501a097da20f7f1fdb97d7c059aa3a22570748b72275c0a70646",
}


class TestArtifactIntegrityHashes(unittest.TestCase):
    def test_all_expected_sha256_hashes(self):
        for rel_path, expected in EXPECTED_SHA256.items():
            full_path = REPO_ROOT / rel_path
            with self.subTest(artifact=rel_path):
                self.assertTrue(full_path.exists(), f"Missing artifact: {full_path}")
                digest = hashlib.sha256(full_path.read_bytes()).hexdigest()
                self.assertEqual(digest, expected, f"SHA-256 mismatch for {rel_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
