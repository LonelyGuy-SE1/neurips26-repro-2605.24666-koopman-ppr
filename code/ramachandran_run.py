# /// script
# dependencies = [
#   "numpy==1.26.4",
#   "scipy==1.15.3",
#   "numba==0.68.1",
#   "deeptime==0.5.0",
#   "matplotlib==3.10.9",
#   "networkx==3.4.2",
#   "seaborn==0.13.2",
# ]
# ///
# Pins match env/requirements.lock.txt (Python 3.10.22), so `uv run --python 3.10 code/ramachandran_run.py` resolves the same
# versions instead of floating to whatever is newest. `uv run --refresh` is only
# needed if a wheel for these exact versions disappears from the index.
"""Self-contained reproduction of the Ramachandran benchmark of arXiv 2605.24666.

Downloads the author repository zip from anonymous.4open.science, patches only
harness knobs (trajectory count/offset, step count, output shard name, and the
number of result files the evaluator aggregates), then runs the authors'
three-step pipeline exactly as shipped:

  04_01 generate trajectories  ->  04_02 EDMD + PR/PPR/TICA/PCCA+ orderings
  ->  04_03 one-step / multi-step evaluation and ratios vs random ordering.

Generation and step 2 are sharded over disjoint trajectory blocks (4 procs);
step 3 aggregates all trajectories in one process.  Prints one machine-readable
RESULT_JSON line plus the authors' summary table.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO_ZIPS = [
    "https://huggingface.co/datasets/Lonelyguyse1/koopman-repro-assets/resolve/main/Koopman-PageRank-C8D3.zip",
    "https://anonymous.4open.science/api/repo/Koopman-PageRank-C8D3/zip",
]
EXPECTED_SHA256 = "75429630682979b660e73b46fdced1ad69f38aa48a090a356b5a632c0d49730e"


def log(msg):
    print(f"[harness {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_repo(work: Path) -> Path:
    import hashlib

    archive = work / "repo.zip"
    last = None
    for url in REPO_ZIPS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=120) as r, open(archive, "wb") as f:
                shutil.copyfileobj(r, f)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if zipfile.is_zipfile(archive) and digest == EXPECTED_SHA256:
                log(f"downloaded {archive.stat().st_size} bytes from {url} (sha256 ok)")
                break
            last = f"bad zip/sha ({archive.stat().st_size} bytes, {digest[:12]})"
        except Exception as exc:  # noqa: BLE001
            last = repr(exc)
    else:
        raise RuntimeError(f"could not download author repo: {last}")

    dest = work / "author"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    log(f"extracted to {dest}: {len(list(dest.rglob('*')))} entries")
    return dest


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"patch anchor {label!r} found {text.count(old)} times")
    return text.replace(old, new)


def patch(root: Path):
    exp = root / "experiments"
    p1 = exp / "04_01_Ramachandran_generate_trajectories.py"
    t = p1.read_text()
    t = replace_once(
        t,
        "n_traj = 20\n",
        'n_traj = int(os.environ.get("KOOPMAN_N_TRAJ", "20"))\n'
        'TRAJ_OFFSET = int(os.environ.get("KOOPMAN_TRAJ_OFFSET", "0"))\n'
        'N_STEPS = int(os.environ.get("KOOPMAN_N_STEPS", "1000000"))\n'
        'STAMP = os.environ.get("KOOPMAN_STAMP", "20")\n',
        "n_traj",
    )
    t = replace_once(
        t,
        "for i in range(n_traj):\n",
        "for j in range(n_traj):\n    i = j + TRAJ_OFFSET\n",
        "traj loop",
    )
    t = replace_once(
        t,
        "traj = simulate(1_000_000, 10, 0.005, 1.0, phi0, psi0, rng_seed=i)",
        "traj = simulate(N_STEPS, 10, 0.005, 1.0, phi0, psi0, rng_seed=i)",
        "simulate steps",
    )
    t = replace_once(
        t,
        'np.save(os.path.join(OUTPUT_DIR, "trajectories_20.npy"),',
        'np.save(os.path.join(OUTPUT_DIR, f"trajectories_20_{STAMP}.npy"),',
        "traj filename",
    )
    p1.write_text(t)

    p2 = exp / "04_02_Ramachandran_edmd_pagerank.py"
    t = p2.read_text()
    t = replace_once(
        t,
        'for traj_i in range(n_traj):\n    print(f"\\n{\'=\'*55}\\nTrajectory {traj_i+1}/{n_traj}")\n'
        "    result = fit_trajectory(all_traj[traj_i], random_seed=traj_i)\n"
        '    out_path = os.path.join(OUTPUT_DIR, f"edmd_results_{traj_i:02d}.npz")',
        'TRAJ_OFFSET = int(os.environ.get("KOOPMAN_TRAJ_OFFSET", "0"))\n'
        "for traj_i in range(n_traj):\n"
        "    g = traj_i + TRAJ_OFFSET\n"
        '    print(f"\\n{\'=\'*55}\\nTrajectory {g+1}/{n_traj+TRAJ_OFFSET}")\n'
        "    result = fit_trajectory(all_traj[traj_i], random_seed=g)\n"
        '    out_path = os.path.join(OUTPUT_DIR, f"edmd_results_{g:02d}.npz")',
        "step2 loop",
    )
    p2.write_text(t)

    p3 = exp / "04_03_Ramachandran_evaluate.py"
    t = p3.read_text()
    t = replace_once(
        t,
        "n_traj = 20\n",
        'n_traj = len(sorted(Path(OUT).glob("edmd_results_*.npz")))\n',
        "step3 n_traj",
    )
    p3.write_text(t)
    log("patched harness knobs only (3 anchors per script, asserted unique)")


def run(cmd, cwd, env, log_path, tag):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh,
                              stderr=subprocess.STDOUT)
    log(f"{tag}: exit {proc.returncode} ({log_path.name})")
    if proc.returncode != 0:
        tail = log_path.read_text().splitlines()[-25:]
        raise RuntimeError(f"{tag} failed:\n" + "\n".join(tail))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-traj", type=int, default=20)
    ap.add_argument("--n-steps", type=int, default=1_000_000)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--work", default="/tmp/koopman_repro")
    args = ap.parse_args()

    t0 = time.time()
    work = Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    root = fetch_repo(work)
    patch(root)
    exp = root / "experiments"
    base = dict(os.environ)
    base["PYTHONUNBUFFERED"] = "1"
    base.setdefault("MPLBACKEND", "Agg")

    n = args.n_traj
    shards = max(1, min(args.shards, n))
    bounds = [round(i * n / shards) for i in range(shards + 1)]
    blocks = [(bounds[i], bounds[i + 1] - bounds[i]) for i in range(shards)
              if bounds[i + 1] > bounds[i]]
    log(f"{n} trajectories in {len(blocks)} blocks: {blocks}")

    # ---- step 1: generation, sharded ----
    procs = []
    for k, (off, count) in enumerate(blocks):
        env = dict(base, KOOPMAN_N_TRAJ=str(count), KOOPMAN_TRAJ_OFFSET=str(off),
                   KOOPMAN_N_STEPS=str(args.n_steps), KOOPMAN_STAMP=str(off),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        lp = logs / f"step1_shard{k}.log"
        fh = open(lp, "w")
        procs.append((k, off, count, lp, fh, subprocess.Popen(
            [sys.executable, "04_01_Ramachandran_generate_trajectories.py"],
            cwd=exp, env=env, stdout=fh, stderr=subprocess.STDOUT)))
    for k, off, count, lp, fh, p in procs:
        rc = p.wait()
        fh.close()
        log(f"step1 shard{k} (seeds {off}..{off+count-1}): exit {rc}")
        if rc != 0:
            raise RuntimeError(f"step1 shard{k} failed:\n" +
                               "\n".join(lp.read_text().splitlines()[-25:]))

    order = [np.load(exp / "data" / f"trajectories_20_{off}.npy") for off, _ in blocks]
    all_traj = np.concatenate(order, axis=0)
    assert all_traj.shape[0] == n, all_traj.shape
    np.save(exp / "data" / "trajectories_20.npy", all_traj)
    log(f"merged trajectories: {all_traj.shape}")
    log(f"step1 done in {(time.time()-t0)/60:.1f} min")

    # ---- step 2: EDMD + rankings, sharded ----
    t1 = time.time()
    procs = []
    for k, (off, count) in enumerate(blocks):
        ddir = work / f"data_shard{k}"
        ddir.mkdir(exist_ok=True)
        np.save(ddir / "trajectories_20.npy", all_traj[off:off + count])
        env = dict(base, KOOPMAN_RAMACHANDRAN_DATA_DIR=str(ddir) + "/",
                   KOOPMAN_RAMACHANDRAN_RESULTS_DIR=str(exp / "results_196_train_only") + "/",
                   KOOPMAN_TRAJ_OFFSET=str(off),
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        lp = logs / f"step2_shard{k}.log"
        fh = open(lp, "w")
        procs.append((k, off, count, lp, fh, subprocess.Popen(
            [sys.executable, "04_02_Ramachandran_edmd_pagerank.py"],
            cwd=exp, env=env, stdout=fh, stderr=subprocess.STDOUT)))
    for k, off, count, lp, fh, p in procs:
        rc = p.wait()
        fh.close()
        log(f"step2 shard{k} (seeds {off}..{off+count-1}): exit {rc}")
        if rc != 0:
            raise RuntimeError(f"step2 shard{k} failed:\n" +
                               "\n".join(lp.read_text().splitlines()[-25:]))
    fitted = sorted((exp / "results_196_train_only").glob("edmd_results_*.npz"))
    assert len(fitted) == n, f"expected {n} result files, got {len(fitted)}"
    log(f"step2 done in {(time.time()-t1)/60:.1f} min ({len(fitted)} fits)")

    # ---- step 3: evaluation, single process aggregation ----
    t2 = time.time()
    env = dict(base,
               KOOPMAN_RAMACHANDRAN_RESULTS_DIR=str(exp / "results_196_train_only") + "/",
               KOOPMAN_RAMACHANDRAN_FIGURE_DIR=str(work / "figures") + "/",
               KOOPMAN_RAMACHANDRAN_EVALUATION_DIR=str(work / "validation"),
               KOOPMAN_RAMACHANDRAN_PLOT_N_MAX="75")
    lp = logs / "step3.log"
    run([sys.executable, "04_03_Ramachandran_evaluate.py"], exp, env, lp, "step3")
    log(f"step3 done in {(time.time()-t2)/60:.1f} min")

    summary = json.loads((work / "validation" / "evaluation_results.json").read_text())
    with np.load(work / "validation" / "trajectory_errors.npz") as z:
        N = z["N"].tolist()
        per_traj = {m: z["E1_" + m] for m in ["PPR", "PR", "TICA", "PCCA+", "Random"]}

    idx = {int(nn): N.index(nn) for nn in (5, 10, 20) if nn in N}
    ratios = {}
    for m in ["PPR", "PR", "TICA", "PCCA+"]:
        ratios[m] = {str(nn): {
            "mean": summary["methods"][m]["paired_ratio_mean"][i],
            "std": summary["methods"][m]["paired_ratio_std"][i],
            "ratio_of_means": summary["methods"][m]["ratio_of_means"][i],
        } for nn, i in idx.items()}

    seed_details = {}
    for m in ["PPR", "PR", "TICA", "PCCA+"]:
        seed_details[m] = {str(nn): (per_traj[m][:, i] / per_traj["Random"][:, i]).tolist()
                           for nn, i in idx.items()}

    payload = {
        "n_trajectories": n,
        "n_frames_per_trajectory": int(all_traj.shape[1]),
        "dictionary_size": summary["dictionary_size"],
        "evaluation_protocol": summary["evaluation_protocol"],
        "alpha": 0.85,
        "n_state_seeds": 4,
        "n": list(idx.keys()),
        "ratios": ratios,
        "seed_details": seed_details,
        "one_step_mse_mean": {m: {str(nn): summary["methods"][m]["one_step_mean"][i]
                                  for nn, i in idx.items()}
                              for m in summary["methods"]},
        "runtime_minutes": (time.time() - t0) / 60,
    }
    print("\n=== authors' summary (tail) ===")
    print("\n".join(lp.read_text().splitlines()[-22:]))
    print("RESULT_JSON " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
