# APPS-Plus offline review — Round 3

Start with [report_round3.md](report_round3.md). This package includes synthetic execution fixtures, score/status evidence from historical Bolton **Validation** only, skill versions and diffs, frozen evaluator excerpts, and a copy of selected Round 2 materials. Round 2 files are preserved as historical artifacts, not current interpretation. No credentials, model weights, raw candidate answer corpora, Test rows or per-question Test caches are included. Historical formal scores cited in the impact report are aggregate quotations, not regraded here.

## Reproduce from the package (Python 3.10+, standard library)

From this `round3/` directory in the GitHub checkout (no ZIP needed):

```sh
python -m unittest discover -s tests -v
python scripts/analyze.py
```

This rebuilds candidate scores, 2×2 matrices, sensitivity and every pairwise metric from `judging/contract_records.jsonl`. To actually rerun the synthetic cases, point to an existing validated Stage 5 jail (Linux chroot, unprivileged uid/gid 65534, hardened no-network shim):

```sh
python scripts/replay.py --repo source_excerpt --jail /your/verified/stage5_jail \
  --out /your/scratch/round3-fixtures --fixtures
```

Script refuses to run candidate code if the uid/no-network/data-isolation probe fails. Historical Val execution requires repository-authorized data access; independent reading and score analysis do not. With a full source checkout and the already provisioned jail:

```sh
python scripts/replay.py --repo /your/source-checkout --round2 ./round2 \
  --jail /your/verified/stage5_jail --out /your/scratch/round3-replay --workers 10
```

The only datasets accepted by the replay are the configured Bolton Val and the named `selection_eval*/results.json` folds that match the Val ledger. It reads no Test data and makes no model/API calls. `judging/replay_inputs.json` binds the original files' SHA-256 values. Hash all package files using `manifest.json` (manifest excludes itself). Exact per-case wall time is machine dependent; no claim of reproducing a historical worker-wide deadline is made.
