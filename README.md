# 🇧🇯 BENIN Fongbe Tonal ASR Challenge 2026 — Pôle 1 : Data Engineering (Personne 1)

Ce dépôt contient l'ensemble des travaux et livrables du **Pôle 1 — Data Engineering (Personne 1)** (initialement développés sur la branche `data-engineering`, fusionnée dans `main`) : exploration, audit du fichier `SampleSubmission.csv`, contrôle qualité acoustique et textuel, analyse linguistique du Fongbé et préparation des jeux de données propres pour le reste de l'équipe.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
sudo apt install ffmpeg   # dépendance système, requise pour --standardize-audio
```

Déposer les fichiers du challenge (non versionnés) dans `data/raw/` : `SampleSubmission.csv`, `Train.csv` et les audios
(directement dans `data/raw/` ou dans `data/raw/{train,test,audios}/`, nommés `<ID>.wav|.flac|.mp3|.ogg`).
Si `Train.csv` n'a pas de colonne `audio_filepath`, les audios sont retrouvés automatiquement à partir de la colonne `ID`.

## Exécution Rapide (Pôle 1)

- **Notebook Jupyter interactif complet (pré-exécuté avec tableaux et graphiques)** :
  `notebooks/Pole1_Data_Engineering_Fongbe.ipynb`
- **Pipeline CLI d'audit et génération des manifests** :
  ```bash
  python -m src.data.run_audit                      # audit + manifests (audio référencé tel quel)
  python -m src.data.run_audit --standardize-audio  # + conversion ffmpeg 16 kHz mono PCM 16-bit dans data/processed/audio
  ```
  Sans `Train.csv`, un petit corpus de démonstration synthétique est généré à la place.
  Vérifier `splits.speaker_disjoint` dans `dataset_metadata_report.json` : il vaut `false` si les `speaker_id`
  sont absents et que le split train/val a dû se replier sur un tirage aléatoire (un avertissement est aussi loggé).
- **Tests unitaires Data Engineering** :
  ```bash
  python -m pytest -v
  ```
  Le test sur `SampleSubmission.csv` est ignoré (skip) si le fichier n'est pas présent dans `data/raw/`.

## Structure du Pôle 1 (Personne 1)
```
Hackathon_1/
├── data/                              # Ignoré par Git (données confidentielles)
│   ├── raw/SampleSubmission.csv       # 9 407 IDs officiels de test
│   ├── processed/                     # Audios standardisés WAV 16kHz mono PCM 16-bit
│   └── manifests/                     # Livrables Personne 1 : train/val/test.jsonl + rapport JSON
├── notebooks/
│   └── Pole1_Data_Engineering_Fongbe.ipynb  # Notebook complet de vos 6 missions Data Engineering
├── src/
│   └── data/
│       ├── config.py                  # Constantes audio (16 kHz, mono, 0.5s–20s)
│       ├── submission_parser.py       # Audit de SampleSubmission.csv & classification des sources
│       ├── audit.py                   # Détection d'anomalies audio/texte (silence, durée, glyphes)
│       ├── preprocess.py              # Conversion FFmpeg 16kHz mono 16-bit PCM (standardize_records)
│       ├── fongbe_phonetics.py        # Analyse linguistique Fongbé (tons, nasales, digraphes, ɖ/ɔ/ɛ)
│       ├── syllabifier.py             # Aperçu syllabique de contrôle ("Un nɔ́ ɖu nǔ" -> "un nɔ1 ɖu nu3")
│       ├── augmentation.py            # Augmentation audio préservant les tons (SNR, gain, vitesse ±5 %, SpecAugment)
│       ├── dataset.py                 # Split sans fuite locuteur & génération des manifests JSONL
│       ├── synthetic_data.py          # Jeu d'essai Fongbé (cas sains + anomalies types)
│       └── run_audit.py               # Point d'entrée CLI Data Engineering
├── tests/
│   └── test_data_pipeline.py          # Suite de tests unitaires du Pôle 1
└── docs/
    ├── DOCUMENTATION.md               # Documentation technique complète Personne 1
    └── trello_planning.md             # Planification Trello
```
