"""Curated catalog of existing datasets relevant to NCLM LV1.

Catalog entries describe upstream datasets; they do not imply that data files
are bundled, downloaded, or automatically cleared for every use.
"""
from __future__ import annotations

from copy import deepcopy

_DATASETS: dict[str, dict] = {
    "emnist_byclass": {
        "name": "EMNIST ByClass",
        "source_url": "https://www.nist.gov/itl/products-and-services/emnist-dataset",
        "download_url": "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
        "publisher": "Gregory Cohen et al.; hosted by NIST",
        "format": "IDX gzip archive",
        "visual_domain": "handwritten_isolated_characters",
        "image_shape": [28, 28],
        "classes": 62,
        "samples": 814255,
        "coverage": "digits, uppercase A-Z, lowercase a-z",
        "license_id": None,
        "rights_status": "review_required",
        "rights_note": "The NIST landing page describes the dataset and citation but does not state a clear license grant. Review the official README and obtain rights clarification where necessary.",
        "integration_status": "existing_importer_and_preparer",
        "nclm_use": "Core LV1 handwritten letter/character source; the current experiment uses the 52-letter subset.",
    },
    "hasyv2": {
        "name": "HASYv2 Handwritten Symbol Database",
        "source_url": "https://zenodo.org/records/259444",
        "download_url": "https://zenodo.org/records/259444/files/HASYv2.tar.bz2?download=1",
        "download_checksum": "MD5 fddf23f36e24b5236f6b3a0880c778e3 (published in the dataset paper)",
        "publisher": "Martin Thoma",
        "format": "PNG images plus CSV classification folds",
        "visual_domain": "handwritten_math_and_symbols",
        "image_shape": [32, 32],
        "classes": 369,
        "samples": 168236,
        "coverage": "369 handwritten symbol classes, including mathematical notation",
        "license_id": "ODbL-1.0",
        "rights_status": "license_declared",
        "rights_note": "Dataset paper describes ODbL. Attribution and share-alike obligations apply; verify the exact Zenodo record and comply with the license before redistribution or deployment.",
        "integration_status": "v0.5.0_download_and_importer",
        "nclm_use": "Additional handwritten symbol domain; not yet wired to the 52-output visual model.",
    },
    "chars74k_english_img": {
        "name": "Chars74K EnglishImg",
        "source_url": "https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/",
        "download_url": "https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/",
        "publisher": "T. E. de Campos, B. R. Babu and M. Varma",
        "format": "PNG class folders and published split lists",
        "visual_domain": "natural_scene_characters",
        "image_shape": None,
        "classes": 62,
        "samples": 7705,
        "coverage": "English digits and Latin letters cropped from natural scenes",
        "license_id": None,
        "rights_status": "review_required",
        "rights_note": "The official page requests acknowledgement and citation but does not state an explicit license grant. Obtain rights clarification before use.",
        "integration_status": "catalog_only",
        "nclm_use": "Potential natural-scene generalization evaluation after rights and source split audit.",
    },
    "chars74k_english_hnd": {
        "name": "Chars74K EnglishHnd",
        "source_url": "https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/",
        "download_url": "https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/",
        "publisher": "T. E. de Campos, B. R. Babu and M. Varma",
        "format": "PNG class folders",
        "visual_domain": "hand_drawn_isolated_characters",
        "image_shape": None,
        "classes": 62,
        "samples": 3410,
        "coverage": "English digits and Latin letters; 55 samples per class",
        "license_id": "ODbL-1.0 (mldata mirror metadata; upstream confirmation required)",
        "rights_status": "review_required",
        "rights_note": "The official Surrey page requests acknowledgement/citation; a separate mldata mirror labels this subset ODbL. Confirm the applicable source terms before use.",
        "integration_status": "catalog_only",
        "nclm_use": "Potential supplementary handwritten domain after rights and split audit.",
    },
    "iam_handwriting": {
        "name": "IAM Handwriting Database",
        "source_url": "https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database",
        "download_url": "https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database",
        "publisher": "University of Bern / IAM database team",
        "format": "forms, lines, sentences, words, XML transcriptions",
        "visual_domain": "handwritten_words_and_lines",
        "image_shape": None,
        "classes": None,
        "samples": None,
        "coverage": "English handwriting at form, line, sentence and word level",
        "license_id": None,
        "rights_status": "restricted_noncommercial_registration",
        "rights_note": "Provider states free availability for non-commercial research and asks users to register. Not a general commercial-use dataset.",
        "integration_status": "catalog_only",
        "nclm_use": "Future sequence/line recognition work; not an isolated-character classifier source.",
    },
    "t_he_version_vi": {
        "name": "T-H-E Dataset Version VI — English subset",
        "source_url": None,
        "download_url": None,
        "publisher": "Upstream source record not established in the supplied repository",
        "format": "CSV with 784 pixel columns and a character label",
        "visual_domain": "handwritten_isolated_characters",
        "image_shape": [28, 28],
        "classes": 52,
        "samples": 52000,
        "coverage": "English uppercase and lowercase letters; importer expects 1,000 originals per English class",
        "license_id": None,
        "rights_status": "review_required",
        "rights_note": "The existing NCLM importer requires an operator rights note, but that note is not legal verification. Confirm the original dataset source and terms before training or redistribution.",
        "integration_status": "existing_optional_training_only_importer",
        "nclm_use": "Legacy optional 52-class training-only source; preserve its separate provenance and do not use as validation/test data.",
    },
    "alphanum": {
        "name": "AlphaNum",
        "source_url": "https://huggingface.co/datasets/louisraedisch/AlphaNum",
        "download_url": "https://huggingface.co/datasets/louisraedisch/AlphaNum",
        "publisher": "Hugging Face dataset repository",
        "format": "ImageFolder ZIP splits",
        "visual_domain": "mixed_handwritten_character_sources",
        "image_shape": [24, 24],
        "classes": None,
        "samples": 108791,
        "coverage": "handwritten letters, numerals and special characters; components include other datasets",
        "license_id": "MIT (dataset card metadata)",
        "rights_status": "review_required",
        "rights_note": "The card declares MIT, but lists upstream datasets including MNIST and AZ Handwritten Alphabets. Audit component provenance, rights and exact class list before adoption.",
        "integration_status": "catalog_only",
        "nclm_use": "Candidate only after component-level provenance and label-mapping audit.",
    },
}


def list_datasets() -> list[dict]:
    """Return a defensive copy of the curated dataset catalog."""
    return [deepcopy(_DATASETS[key]) | {"id": key} for key in sorted(_DATASETS)]


def get_dataset(dataset_id: str) -> dict:
    """Return one catalog entry or raise a useful KeyError."""
    key = dataset_id.strip().lower()
    if key not in _DATASETS:
        raise KeyError(f"Unknown dataset id {dataset_id!r}; available: {', '.join(sorted(_DATASETS))}")
    return deepcopy(_DATASETS[key]) | {"id": key}


__all__ = ["get_dataset", "list_datasets"]
