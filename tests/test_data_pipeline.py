"""Tests unitaires complets du Pôle 1 — Data Engineering (Personne 1)."""

import shutil
import tempfile
import unittest
import wave
from pathlib import Path

from src.data.syllabifier import syllabify
from src.data.fongbe_phonetics import (
    normalize_fongbe_text,
    analyze_fongbe_linguistics,
    detect_unexpected_characters,
)
from src.data.submission_parser import audit_sample_submission, categorize_subset_quality
from src.data.dataset import (
    create_manifest_entry,
    split_by_speaker,
    build_test_manifest_from_submission,
)
from src.data.synthetic_data import generate_demo_dataset
from src.data.audit import audit_dataset_records
from src.data.config import RAW_DATA_DIR
from src.data.audit import inspect_audio_file
from src.data.preprocess import standardize_records

SAMPLE_SUBMISSION_CSV = RAW_DATA_DIR / "SampleSubmission.csv"


class TestPole1DataEngineering(unittest.TestCase):

    @unittest.skipUnless(SAMPLE_SUBMISSION_CSV.exists(), "data/raw/SampleSubmission.csv absent (données confidentielles non versionnées)")
    def test_sample_submission_audit_and_test_manifest(self):
        sample_csv = SAMPLE_SUBMISSION_CSV
        report = audit_sample_submission(sample_csv)
        self.assertEqual(report["total_rows"], 9407)
        self.assertEqual(report["missing_sequence_count"], 31)
        self.assertIn("test_000186", report["missing_sequence_ids"])
        self.assertTrue(report["is_strictly_monotonic"])

        test_entries = build_test_manifest_from_submission(sample_csv)
        self.assertEqual(len(test_entries), 9407)
        self.assertEqual(test_entries[0]["id"], "test_000001")
        self.assertEqual(test_entries[-1]["id"], "test_009438")

    def test_syllabification_and_special_chars(self):
        self.assertEqual(syllabify("Un nɔ́ ɖu nǔ"), "un nɔ1 ɖu nu3")
        self.assertEqual(syllabify("kutɔ́nu"), "ku tɔ1 nu")
        norm = normalize_fongbe_text("ɖɔ ɛ")
        self.assertIn("ɖ", norm)
        self.assertIn("ɔ", norm)
        self.assertIn("ɛ", norm)

    def test_linguistic_analysis_and_unexpected_chars(self):
        bad = detect_unexpected_characters("12:4 Xó ɔ́ ε")
        self.assertIn("ε", bad)  # Epsilon grec détecté comme anomalie d'encodage

        stats = analyze_fongbe_linguistics(["Un nɔ́ ɖu nǔ", "Gbɛtɔ́ kpódó xwé kpó"])
        self.assertEqual(stats["total_sentences"], 2)
        self.assertGreater(stats["special_fongbe_chars"].get("ɔ", 0), 0)
        self.assertGreater(stats["digraph_frequencies"].get("gb", 0), 0)
        self.assertGreater(stats["nasal_vowel_frequencies"].get("un", 0), 0)

    def test_anomaly_detection_and_speaker_disjoint_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            demo = generate_demo_dataset(tmp)
            import pandas as pd
            raw_df = pd.read_csv(demo["train_csv"])
            audit = audit_dataset_records(raw_df.to_dict("records"))

            # Le jeu démo contient 15 lignes dont 3 anomalies bloquantes (too_short, silent, empty_transcript)
            self.assertEqual(audit["total_records_audited"], 15)
            self.assertEqual(audit["clean_records_count"], 12)
            self.assertEqual(audit["rejected_records_count"], 3)

            # Une cellule vide lue par pandas (NaN) doit être détectée comme transcription vide, pas comme "nan"
            empty_row = next(r for r in audit["records"] if r["ID"] == "train_000015")
            self.assertEqual(empty_row["Target"], "")
            self.assertIn("empty_transcript", empty_row["anomaly_flags"])

            # Train.csv réel sans colonne audio_filepath : l'audio doit être retrouvé par l'ID
            audio_dir = Path(demo["train_csv"]).parent / "demo_audio"
            id_only = raw_df.drop(columns=["audio_filepath"]).to_dict("records")
            audit_by_id = audit_dataset_records(id_only, audio_dir=audio_dir)
            self.assertEqual(audit_by_id["clean_records_count"], 12)
            self.assertEqual(audit_by_id["anomalies_summary"]["missing_or_corrupted_audio"], 0)

            clean_entries = [
                create_manifest_entry(
                    r["audio_filepath"],
                    r["Target"],
                    r["duration"],
                    r["speaker_id"],
                    r["ID"],
                    categorize_subset_quality(r),
                )
                for r in audit["records"]
                if r["is_clean_for_training"]
            ]
            train, val = split_by_speaker(clean_entries, val_ratio=0.25, seed=42)
            train_spks = {r["speaker_id"] for r in train}
            val_spks = {r["speaker_id"] for r in val}
            self.assertEqual(len(train_spks.intersection(val_spks)), 0)

    def test_speaker_split_fallback_warns_without_speaker_ids(self):
        records = [{"id": f"r{i}", "speaker_id": "unknown"} for i in range(10)]
        with self.assertLogs("src.data.dataset", level="WARNING") as logs:
            train, val = split_by_speaker(records, val_ratio=0.2, seed=0)
        self.assertTrue(train and val)
        self.assertEqual(len(train) + len(val), 10)
        self.assertTrue(any("Repli sur un split aléatoire" in m for m in logs.output))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg absent du PATH")
    def test_standardize_records_converts_to_16k_mono(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "raw" / "train_000001.wav"
            src.parent.mkdir()
            t = np.linspace(0, 1.0, 44100, endpoint=False)
            stereo = (0.3 * np.stack([np.sin(2 * np.pi * 200 * t)] * 2, axis=1) * 32767).astype(np.int16)
            with wave.open(str(src), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(stereo.tobytes())

            rec = {"ID": "train_000001", "audio_filepath": str(src), **inspect_audio_file(str(src))}
            self.assertTrue(rec["needs_resampling"])
            stats = standardize_records([rec], tmp / "processed")
            self.assertEqual(stats["converted"], 1)
            self.assertEqual(rec["audio_filepath"], str(tmp / "processed" / "train_000001.wav"))
            out = inspect_audio_file(rec["audio_filepath"])
            self.assertEqual((out["samplerate"], out["channels"], out["bit_depth"]), (16000, 1, 16))
            self.assertFalse(out["needs_resampling"])

    def test_wave_backend_handles_stereo_and_24bit(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmpdir:
            t = np.linspace(0, 1.0, 16000, endpoint=False)
            tone = 0.5 * np.sin(2 * np.pi * 200 * t)
            for sampwidth in (2, 3):
                path = Path(tmpdir) / f"st_{sampwidth}.wav"
                scale = 2 ** (8 * sampwidth - 1) - 1
                ints = np.repeat((tone * scale).astype(np.int32), 2)  # stéréo entrelacé
                raw = b"".join(int(v).to_bytes(sampwidth, "little", signed=True) for v in ints)
                with wave.open(str(path), "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(sampwidth)
                    wf.setframerate(16000)
                    wf.writeframes(raw)
                info = inspect_audio_file(str(path), backend="wave")
                self.assertFalse(info["corrupted"])
                self.assertEqual(info["channels"], 2)
                self.assertAlmostEqual(info["duration"], 1.0, places=3)
                self.assertAlmostEqual(info["peak_amplitude"], 0.5, places=2)
                self.assertAlmostEqual(info["rms_energy"], 0.5 / np.sqrt(2), places=2)

    def test_augmentation_is_random_by_default_and_reproducible_with_seed(self):
        import numpy as np
        from src.data.augmentation import add_gaussian_noise, random_gain, spec_augment
        wav = (0.3 * np.sin(np.linspace(0, 200, 8000))).astype(np.float32)
        self.assertFalse(np.array_equal(add_gaussian_noise(wav), add_gaussian_noise(wav)))
        gains = {float(np.max(random_gain(wav))) for _ in range(5)}
        self.assertGreater(len(gains), 1)
        np.testing.assert_array_equal(
            add_gaussian_noise(wav, rng=np.random.default_rng(7)),
            add_gaussian_noise(wav, rng=np.random.default_rng(7)),
        )
        mel = np.random.default_rng(0).normal(size=(100, 80))
        np.testing.assert_array_equal(
            spec_augment(mel, rng=np.random.default_rng(3)), spec_augment(mel, rng=np.random.default_rng(3))
        )

    def test_speed_perturb_changes_length_within_tonal_safe_bounds(self):
        import numpy as np
        from src.data.augmentation import speed_perturb
        wav = np.sin(np.linspace(0, 100, 16000)).astype(np.float32)
        out, factor = speed_perturb(wav, rng=np.random.default_rng(1))
        self.assertTrue(0.95 <= factor <= 1.05)
        self.assertEqual(len(out), int(round(len(wav) / factor)))
        with self.assertRaises(ValueError):
            speed_perturb(wav, min_factor=0.8, max_factor=1.2)


if __name__ == "__main__":
    unittest.main()
