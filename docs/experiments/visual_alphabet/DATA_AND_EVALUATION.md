# Data and evaluation protocol

1. Generate data with a fixed seed and retain `manifest.jsonl`.
2. Fit class centroids using only `train` examples.
3. Set the distance-abstention threshold using only `validation` examples.
4. Run final evaluation on `test` after the model is frozen.
5. Report overall accuracy including abstentions, coverage, accuracy among covered predictions, per-class accuracy and a confusion matrix.
6. Preserve model version, dataset root, split and output report.

The built-in generator samples fonts installed on the machine, so results may vary by platform. The seed makes geometric/random choices repeatable but cannot make different font installations identical. Document OS, Python version, package versions and available fonts when comparing runs.

Do not tune the model after repeatedly inspecting the test split and still call that split held-out. Create a new test set for a new final evaluation after changes.


## Visual alphabet V2 data rules

- The optional T-H-E Version VI English subset belongs in a separate training-only directory. It must not be copied into EMNIST validation or test splits.
- Import records the CSV hash, class mapping, source labels, image hashes and the user-supplied rights note. Confirm dataset reuse terms independently before import; the importer cannot establish permission.
- Before training, exact image hashes are checked against the EMNIST validation and test splits. A detected overlap stops the run.
- V2 validation metrics are used for candidate selection. The untouched EMNIST test set is reserved for the final V1/V2 comparison. Keep both reports and checkpoints so a candidate can be rejected without losing the last accepted model.
- Do not commit the imported T-H-E dataset; the repository `.gitignore` excludes the generated `datasets/the_v6_english_train/` directory.
