# Finding Koopman Invariant Subspaces via Personalized PageRank: arXiv:2605.24666

On the three-well Ramachandran benchmark, Personalized PageRank (PPR) ordering of EDMD observables gives a one-step error ratio to random ordering of 0.295 ± 0.045 at N=5 and 0.376 ± 0.066 at N=10 over 20 seeds, well below PCCA+ at 0.668 ± 0.089 and 0.776 ± 0.126. These values match the reported 0.30 ± 0.04, 0.38 ± 0.06, 0.68 ± 0.11, and 0.77 ± 0.14.

Result: verified.

## Reproduce

Install the pinned environment from `env/requirements.lock.txt`, then get the upstream author code from https://anonymous.4open.science/r/Koopman-PageRank-C8D3/ (sha256 `75429630682979b660e73b46fdced1ad69f38aa48a090a356b5a632c0d49730e`); `code/ramachandran_run.py` downloads and verifies that archive, patches only harness knobs, and runs the authors' three-step pipeline. Run:

```bash
python code/ramachandran_run.py
```

It prints a `RESULT_JSON` line with per-method ratios and writes logs plus validation output under its work directory. Recorded outputs are in `results/verdict.json`, `results.json`, `results/summary.md`, and `results/paired_stats.json`; `extension/analyze.py` regenerates `extension/per_seed_ratios.csv` and `extension/paired_stats.json` from the recorded per-seed errors when that tensor is present.

Compute: 8 vCPU, 32 GB memory per run

## Links

- Space: https://huggingface.co/spaces/Lonelyguyse1/neurips26-repro-2605.24666-koopman-ppr
- Dataset: https://huggingface.co/datasets/Lonelyguyse1/neurips26-repro-trace-2605.24666-koopman-ppr
- Paper: https://arxiv.org/abs/2605.24666
