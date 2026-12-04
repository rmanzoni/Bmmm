#!/usr/bin/env python3
"""
Fast m(KKpi) histogram for the R(Ds) BParking ntuples.

Speed-ups vs. the threaded numpy version:
  * one compiled (numba) pass per chunk: cuts + histogram fused, no temporaries
  * process pool, largest files scheduled first (fewer stragglers at the end)
  * one BLAS/OpenMP thread per worker (no oversubscription)
  * optional --cache-dir: first run dumps the 13 needed branches as raw .npz on
    local disk; later runs skip ROOT decompression entirely (cut tuning loop)
"""

import os

# Must be set before numpy is imported, in every process.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import glob
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import numba

DEFAULT_INPUT_DIR = (
    "/pnfs/psi.ch/cms/trivcat/store/user/manzoni/"
    "rds_data_bparking2018_free_04nov26/"
    "Run2018D/ParkingBPH1/"
    "rds_data_bparking2018_free_04nov26_UL2018_MiniAODv2_v1/"
    "261104_083310/0000/"
)

TREE_NAME = "tree"

# Order matters: it is the argument order of the kernel below.
BRANCHES = [
    "kkpi_mass",
    "mass",
    "free_ds_prob",
    "free_phi_prob",
    "free_bs_prob",
    "free_ds_lxy_sig",
    "k2_pt",
    "pi_pt",
    "kk_mass",
    "mu_charge",
    "pi_charge",
    "k1_charge",
    "k2_charge",
]


# --------------------------------------------------------------------------- #
# Compiled kernel: selection + histogram in a single pass over the chunk.
# Comparisons are written as "if not (cut): continue" so NaNs fail every cut,
# exactly like the numpy masks. No fastmath, for the same reason.
# --------------------------------------------------------------------------- #
@numba.njit(cache=True, nogil=True)
def select_and_fill(hist, edges, xmin, xmax, width, fbins, c,
                    kkpi_mass, mass, ds_prob, phi_prob, bs_prob, ds_lxy_sig,
                    k2_pt, pi_pt, kk_mass, mu_q, pi_q, k1_q, k2_q):
    nbins = hist.size
    n_sel = 0
    for i in range(kkpi_mass.size):
        if not (mass[i] < c[0]):
            continue
        if not (ds_prob[i] > c[1]):
            continue
        if not (phi_prob[i] > c[2]):
            continue
        if not (bs_prob[i] > c[3]):
            continue
        if not (ds_lxy_sig[i] > c[4]):
            continue
        if not (k2_pt[i] > c[5]):
            continue
        if not (pi_pt[i] > c[6]):
            continue
        if not (mu_q[i] * pi_q[i] < 0):
            continue
        if not (k1_q[i] * k2_q[i] < 0):
            continue
        if not (abs(kk_mass[i] - c[7]) < c[8]):
            continue

        n_sel += 1

        x = kkpi_mass[i]
        if x >= xmin and x <= xmax:
            # Same recipe as np.histogram for uniform bins, in the branch dtype:
            # index estimate, then a correction against the exact bin edges, so
            # values sitting on a bin edge land in the same bin as before.
            b = int((x - xmin) / width * fbins)
            if b == nbins:          # x == xmax goes in the last bin
                b -= 1
            if x < edges[b]:
                b -= 1
            elif b != nbins - 1 and x >= edges[b + 1]:
                b += 1
            hist[b] += 1
    return n_sel


# Cut values. They are cast to the branch dtype (float32) before comparing,
# exactly as numpy does for "array > python_float", so candidates sitting on a
# cut boundary are treated identically to the numpy version.
CUTS = [5.3, 0.1, 0.05, 0.01, 5.0, 1.0, 1.0, 1.020, 0.015]


def _fill(hist, a, xmin, xmax):
    t = a["kkpi_mass"].dtype.type          # float32 for these ntuples
    c = np.array(CUTS, dtype=a["mass"].dtype)
    edges = np.linspace(xmin, xmax, hist.size + 1).astype(t)
    lo, hi = t(xmin), t(xmax)
    return select_and_fill(hist, edges, lo, hi, hi - lo, t(hist.size), c,
                           *(a[b] for b in BRANCHES))


# --------------------------------------------------------------------------- #
# Chunk sources: ROOT (optionally writing the cache) or the local .npz cache
# --------------------------------------------------------------------------- #
def _cache_path(cache_dir, filename):
    return os.path.join(cache_dir, os.path.splitext(os.path.basename(filename))[0])


def _iter_cache(cdir):
    for p in sorted(glob.glob(os.path.join(cdir, "chunk_*.npz"))):
        with np.load(p) as z:
            yield {b: z[b] for b in BRANCHES}


def _iter_root(filename, step_size, cdir):
    import uproot

    tmp = None
    if cdir:
        tmp = cdir + f".tmp{os.getpid()}"
        os.makedirs(tmp, exist_ok=True)

    with uproot.open(filename) as f:
        if TREE_NAME not in f:
            raise KeyError("Missing tree")
        tree = f[TREE_NAME]
        for j, a in enumerate(tree.iterate(BRANCHES, step_size=step_size, library="np")):
            if tmp:
                np.savez(os.path.join(tmp, f"chunk_{j:05d}.npz"), **a)  # uncompressed
            yield a

    if tmp:
        os.replace(tmp, cdir)  # atomic: a half-written cache is never picked up


def process_file(filename, bins, xmin, xmax, step_size, cache_dir):
    hist = np.zeros(bins, dtype=np.int64)
    n_total = 0
    n_selected = 0

    try:
        cdir = _cache_path(cache_dir, filename) if cache_dir else None
        if cdir and os.path.isdir(cdir):
            source = _iter_cache(cdir)
        else:
            source = _iter_root(filename, step_size, cdir)

        for a in source:
            n_total += len(a["kkpi_mass"])
            n_selected += _fill(hist, a, xmin, xmax)

        return hist, n_total, n_selected, None

    except Exception as exc:
        return hist, n_total, n_selected, str(exc)


def _warmup():
    """Compile (or load from numba's disk cache) once per worker, off the clock."""
    h = np.zeros(1, dtype=np.int64)
    f = np.zeros(1, dtype=np.float32)
    i = np.zeros(1, dtype=np.int32)
    _fill(h, {b: (i if b.endswith("charge") else f) for b in BRANCHES}, 0.0, 1.0)


# --------------------------------------------------------------------------- #
def make_plot(total_hist, args, selected_events):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.linspace(args.xmin, args.xmax, args.bins + 1)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.stairs(total_hist, edges, linewidth=1.6,
              label=f"Selected candidates ({selected_events:,})")
    ax.set_xlabel(r"$m(KK\pi)$ [GeV]", fontsize=14)
    ax.set_ylabel("Candidates / bin", fontsize=14)
    ax.set_title("Run2018D - B Parking")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{args.output}.png", dpi=180)
    fig.savefig(f"{args.output}.pdf")
    np.save(f"{args.output}_hist.npy", total_hist)  # handy for bin-by-bin checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", default="kkpi_mass")
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--xmin", type=float, default=4.8)
    parser.add_argument("--xmax", type=float, default=6.0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Worker processes (one file per task)")
    parser.add_argument("--step-size", default="128 MB",
                        help="Uproot chunk size per worker")
    parser.add_argument("--cache-dir", default=None,
                        help="Local dir for an uncompressed copy of the 13 branches "
                             "(e.g. /scratch/$USER/kkpi_cache). First run fills it, "
                             "later runs read from it and never touch /pnfs.")
    parser.add_argument("--max-files", type=int, default=None,
                        help="Only process the first N files (for quick tests)")
    args = parser.parse_args()

    files = glob.glob(os.path.join(args.input_dir, "*.root"))
    if not files:
        raise RuntimeError("No ROOT files found!")
    files.sort()
    if args.max_files:
        files = files[: args.max_files]

    # Largest first: the long files start immediately instead of finishing last.
    files.sort(key=os.path.getsize, reverse=True)

    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)

    print(f"Found {len(files)} ROOT files")
    print(f"Workers: {args.workers}")
    print(f"Chunk size: {args.step_size}")
    if args.cache_dir:
        n_cached = sum(os.path.isdir(_cache_path(args.cache_dir, f)) for f in files)
        print(f"Cache: {args.cache_dir} ({n_cached}/{len(files)} files cached)")

    _warmup()  # compile once in the parent so the numba disk cache exists

    start = time.time()
    total_hist = np.zeros(args.bins, dtype=np.int64)
    total_events = 0
    selected_events = 0
    failed_files = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_warmup) as ex:
        futures = {
            ex.submit(process_file, fn, args.bins, args.xmin, args.xmax,
                      args.step_size, args.cache_dir): fn
            for fn in files
        }
        for i, fut in enumerate(as_completed(futures), 1):
            hist, n, ns, error = fut.result()
            total_hist += hist
            total_events += n
            selected_events += ns
            if error:
                failed_files += 1
                print(f"\nERROR: {os.path.basename(futures[fut])}: {error}")

            elapsed = time.time() - start
            print(f"\rProcessed {i}/{len(files)} files | {total_events:,} events | "
                  f"{selected_events:,} selected | {elapsed:.1f} s",
                  end="", flush=True)

    elapsed = time.time() - start

    print("\n\nProcessing summary")
    print("------------------")
    print(f"Files:                {len(files)}")
    print(f"Failed files:         {failed_files}")
    print(f"Total events:         {total_events:,}")
    print(f"Selected events:      {selected_events:,}")
    if total_events:
        print(f"Selection efficiency: {100 * selected_events / total_events:.3f}%")
    print(f"Processing time:      {elapsed:.1f} s")
    if elapsed > 0:
        print(f"Throughput:           {total_events / elapsed:,.0f} events/s")

    make_plot(total_hist, args, selected_events)
    print(f"\nSaved {args.output}.png, {args.output}.pdf, {args.output}_hist.npy")


if __name__ == "__main__":
    main()