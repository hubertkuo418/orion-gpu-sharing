"""Where experiment outputs (results/, figures, tables) are read from and written to.

Default: <repo>/results. Override, in this order:
  1. environment variable ORION_RESULTS=/path/to/results
  2. experiments/results_dir: one line with the path (machine-local, gitignored)
"""
import os

ORION = os.path.expanduser("~/orion")
LOCAL_FILE = os.path.join(ORION, "experiments", "results_dir")


def results_dir():
    p = os.environ.get("ORION_RESULTS", "")
    if not p and os.path.exists(LOCAL_FILE):
        p = open(LOCAL_FILE).read().strip()
    p = os.path.expanduser(p) if p else f"{ORION}/results"
    parent = os.path.dirname(p.rstrip("/"))
    if not os.path.isdir(parent):
        # e.g. the external disk is not mounted: fail instead of writing somewhere unexpected
        raise SystemExit(f"[orion] results dir {p}: {parent} does not exist "
                         f"(external disk not mounted? e.g. `udisksctl mount -b /dev/sda2`)")
    os.makedirs(p, exist_ok=True)
    return p
