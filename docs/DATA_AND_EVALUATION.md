# Data and evaluation protocol

1. Generate data with a fixed seed and retain `manifest.jsonl`.
2. Fit class centroids using only `train` examples.
3. Set the distance-abstention threshold using only `validation` examples.
4. Run final evaluation on `test` after the model is frozen.
5. Report overall accuracy including abstentions, coverage, accuracy among covered predictions, per-class accuracy and a confusion matrix.
6. Preserve model version, dataset root, split and output report.

The built-in generator samples fonts installed on the machine, so results may vary by platform. The seed makes geometric/random choices repeatable but cannot make different font installations identical. Document OS, Python version, package versions and available fonts when comparing runs.

Do not tune the model after repeatedly inspecting the test split and still call that split held-out. Create a new test set for a new final evaluation after changes.
