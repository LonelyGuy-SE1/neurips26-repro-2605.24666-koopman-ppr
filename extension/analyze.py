"""Post-process the 20-seed rerun into a per-seed table + paired stats.

Reads validation/trajectory_errors.npz (per-seed one-step errors for every N)
and writes per_seed_ratios.csv and paired_stats.json next to it.  Pure
post-processing: no re-simulation, no writes outside this directory.

The error tensor ships with this Space at
extension/ramachandran_20seed_20261204/validation/trajectory_errors.npz (82 KB).
If a partial clone is missing it, the script prints where to get it and skips
the regeneration instead of dying on a traceback: per_seed_ratios.csv and
paired_stats.json in this directory already carry the same numbers as text.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RUN = HERE / "ramachandran_20seed_20261204"
NPZ = RUN / "validation" / "trajectory_errors.npz"
NPZ_URL = ("https://huggingface.co/spaces/Lonelyguyse1/neurips26-repro-2605.24666-koopman-ppr"
           "/resolve/main/extension/ramachandran_20seed_20261204/validation/trajectory_errors.npz")
METHODS = ["PPR", "PR", "TICA", "PCCA+"]
NS = [5, 10, 15, 20, 40]


def usable(path: Path) -> bool:
    """True only for the real 82 KB npz (a git-LFS pointer is a ~130 B text file)."""
    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
        return magic[:2] == b"PK" and path.stat().st_size > 4096
    except OSError:
        return False


def main() -> int:
    if not usable(NPZ):
        print(
            f"[analyze] {NPZ.relative_to(HERE)} is missing or is a git-LFS pointer,\n"
            f"[analyze] not the 82,369-byte error tensor. Skipping the validation block;\n"
            f"[analyze] no committed file is touched.\n"
            f"[analyze] The tensor ships with this Space as a Hub binary. Fetch it with:\n"
            f"[analyze]   curl -L -o {NPZ.relative_to(HERE)} \\\n"
            f"[analyze]     {NPZ_URL}\n"
            f"[analyze] The committed outputs in this directory already carry the same\n"
            f"[analyze] numbers as text: per_seed_ratios.csv (100 rows) and\n"
            f"[analyze] paired_stats.json (per-N means, paired t, Wilcoxon, wins).",
            file=sys.stderr,
        )
        return 0

    with np.load(NPZ) as z:
        N = z["N"].tolist()
        E1 = {m: z["E1_" + m] for m in METHODS + ["Random"]}

    idx = {n: N.index(n) for n in NS if n in N}
    n_seeds = E1["Random"].shape[0]

    rows = []
    for n, i in idx.items():
        for s in range(n_seeds):
            rand = E1["Random"][s, i]
            row = {"N": n, "seed": s, "random_err": rand}
            for m in METHODS:
                row[f"{m}_err"] = E1[m][s, i]
                row[f"{m}_ratio"] = E1[m][s, i] / rand
            rows.append(row)

    with open(HERE / "per_seed_ratios.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    out = {"n_seeds": n_seeds, "source": str(NPZ.relative_to(HERE)), "by_N": {}}
    for n, i in idx.items():
        p, c = E1["PPR"][:, i], E1["PCCA+"][:, i]
        r, t = E1["PR"][:, i], E1["TICA"][:, i]
        rp, rc = p / E1["Random"][:, i], c / E1["Random"][:, i]
        diff = c - p
        out["by_N"][str(n)] = {
            "ppr_ratio_mean": float(rp.mean()), "ppr_ratio_sd": float(rp.std(ddof=0)),
            "pcca_ratio_mean": float(rc.mean()), "pcca_ratio_sd": float(rc.std(ddof=0)),
            "pr_ratio_mean": float((r / E1["Random"][:, i]).mean()),
            "tica_ratio_mean": float((t / E1["Random"][:, i]).mean()),
            "random_err_mean": float(E1["Random"][:, i].mean()),
            "ppr_err_mean": float(p.mean()), "pcca_err_mean": float(c.mean()),
            "gap_pcca_minus_ppr": float(diff.mean()),
            "gap_sem": float(diff.std(ddof=1) / np.sqrt(len(diff))),
            "paired_t": float(stats.ttest_rel(c, p).statistic),
            "paired_t_p": float(stats.ttest_rel(c, p).pvalue),
            "wilcoxon_p": float(stats.wilcoxon(c, p).pvalue),
            "ppr_beats_pcca": int((p < c).sum()), "n": int(len(p)),
        }

    (HERE / "paired_stats.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["by_N"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
