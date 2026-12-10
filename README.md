# HPPSO Reviewer 2 experimental evidence - 11 December 2026

This frozen snapshot contains the expanded code, pinned dependencies, configurations, saved instances, split/provenance records, raw experimental results, statistical analyses and figure/table sources used by the revised manuscript. It includes the three representative runtime replay datasets/75 optimizer trials and all 540 function-specific interaction estimates.

Download `HPPSO_evidence_2026-12-11.zip`, verify its SHA-256 against `SHA256SUMS.txt`, and extract it. `EVIDENCE_SHA256.json` verifies every included file. Follow `manuscript_r2/revision_2026-12-11/README.md` for the new analyses and `HPPSO-main/REPRODUCE_R2.md` for the original experimental runners. The older review and original source files are retained as an audit trail; the 11 December completion supersedes their outstanding-item assessments.

The manuscript PDF, final source and bibliography are distributed separately so they can cite this exact experimental evidence commit. The archive preserves the preceding manuscript source for deterministic assembly and includes all required figure/build assets.

The local T20 objective restores the MATLAB source's commented valve-point term and retains zero prohibited-zone weight. It is qualified as a restored local variant. Its bounds match the inspected MATLAB code; it is excluded from the primary 21-task engineering rank panel. Source text, fixed commit and blob hashes are in `source_records.json`, with its GPLv3 source license alongside.

Raw optimization records are preserved. The new timing replay is explicitly diagnostic. New analysis intervals do not establish independence across overlapping data partitions, and the archive does not claim a prospective nested evaluation or genuinely nondifferentiable training experiment.
