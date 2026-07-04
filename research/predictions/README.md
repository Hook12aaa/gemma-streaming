# Predictions

Each `*_PREDICTIONS.md` records an experiment's expected numbers, hashed with SHA-256 into a `.sha256` sidecar *before* the measurement was taken. `RESEARCH.md.sha256` locks the log's prediction block the same way. Re-check all five with `bash research/verify.sh` from the repository root, which prints `INTEGRITY_OK` for each file whose sealed content is unchanged.
