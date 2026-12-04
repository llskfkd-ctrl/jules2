"""Run every configuration of research/grid/grid.json through the ORIGINAL bot (run_original.py, unchanged engine,
common cost model). Already finished configurations are skipped, so the script can be restarted.

  python research/grid_run.py [parallel=2]
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
G = json.loads((ROOT / "research" / "grid" / "grid.json").read_text(encoding="utf-8"))
LOGS = ROOT / "research" / "logs"; LOGS.mkdir(parents=True, exist_ok=True)


def one(item):
    name, over = item
    if (ROOT / "research" / "results" / f"orig_{name}" / "trades.csv").exists():
        return name, "skip"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(LOGS / f"orig_{name}.log", "w") as log:
        r = subprocess.run([sys.executable, "research/run_original.py", G["base_env"], name, *over],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(name, "ok" if r.returncode == 0 else f"FAILED {r.returncode}", flush=True)
    return name, r.returncode


if __name__ == "__main__":
    par = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    with ThreadPoolExecutor(par) as ex:
        list(ex.map(one, G["configs"].items()))
    print("grid done", flush=True)
