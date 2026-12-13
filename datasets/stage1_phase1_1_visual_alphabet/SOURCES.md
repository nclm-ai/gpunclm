# Dataset sources, attribution, and usage status

## Primary source: EMNIST ByClass

- Official landing page: https://www.nist.gov/itl/products-and-services/emnist-dataset
- Official binary archive: https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip
- Official README: https://biometrics.nist.gov/cs_links/EMNIST/Readme.txt
- Paper: Gregory Cohen, Saeed Afshar, Jonathan Tapson, and André van Schaik (2017), “EMNIST: an extension of MNIST to handwritten letters,” https://arxiv.org/abs/1702.05373v1
- Attribution: Gregory Cohen, Saeed Afshar, Jonathan Tapson, André van Schaik, The MARCS Institute for Brain, Behaviour and Development, Western Sydney University; NIST hosts the EMNIST dataset page.

NIST describes EMNIST as handwritten characters derived from NIST Special Database 19. ByClass contains 62 unbalanced classes; this phase keeps the distinct uppercase and lowercase letters and ignores the ten digit classes. The download command retrieves the NIST archive and README and records SHA-256 hashes. The prepare command preserves original ByClass label IDs and source train/test provenance in each manifest row.

The numeric label-to-character convention (0–9 digits, 10–35 uppercase, 36–61 lowercase) and stored-image transpose were cross-checked against the [Heliosoph EMNIST README mirror](https://huggingface.co/datasets/Heliosoph/EMNIST/blob/main/README.md), which is a secondary source, not the NIST license authority. The NCLM downloader first looks for a ByClass mapping member in the NIST archive, then parses a table from the downloaded NIST README. If neither is present, it explicitly records a canonical-order fallback; `class_mapping.json` in this source-only tree is marked as a specification mapping and is replaced/revalidated by the download command.

### Licensing / redistribution status

**No license is asserted by this project.** The NIST landing page documents the source, format, split contents, authors, and citation, but the online material reviewed for this implementation did not establish a clear dataset license grant or redistribution permission. A U.S. government origin is not treated here as an automatic license conclusion for the converted dataset. Before commercial use, redistribution, or sharing derived data, review the downloaded official `Readme.txt` and obtain rights clarification from the dataset maintainers/NIST as needed. The code writes this status into the acquisition and preparation metadata rather than guessing a license.

## Additional printed-letter domain investigation

No additional printed-letter data is mixed into the primary handwritten EMNIST domain in this phase.

- **Font Atlas 100K** (Hugging Face dataset card: https://huggingface.co/datasets/bodhisattamaiti/FontAtlas-100K) declares CC BY 4.0 for the curated dataset and describes 100,000 synthetic grayscale single-line English text images rendered from Google Fonts whose source font software remains OFL 1.1. The card says it has exact line transcripts and ink bounds, but does not provide character-level boxes. It is an OCR/typography corpus, not an isolated 52-class character dataset; no samples are incorporated in this phase. It may be a future *printed/rendered line* domain after a separately validated character-segmentation pipeline.
- **Letters of the Alphabet** (Mendeley Data DOI/record `cffdt26cw6`, catalog description: https://datasetcatalog.nlm.nih.gov/dataset?q=0001425108) is described as 460 30×30 letter images and the catalog lists CC BY 4.0. The available catalog description does not establish whether samples are handwritten or printed, nor enough provenance to keep the domain unambiguous. It is not incorporated pending inspection of the original deposit and labels.
- The UCI Letter Recognition dataset is CC BY 4.0 but provides 16 tabular statistical features per character, not source images, so it is not a visual-image source for this phase: https://archive.ics.uci.edu/dataset/59/letter+recognition.

A separate printed domain must retain its own source-specific license, source split, visual-domain label, font/source metadata, and independent evaluation. Do not merge handwriting and print counts or report a combined metric without domain-stratified results.
