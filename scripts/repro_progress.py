"""Watch the competitor reproduction run (scripts/competitor_repro.py) in a terminal.

Usage:  python3 scripts/repro_progress.py          (refreshes every 20 s; Ctrl+C to stop)
        python3 scripts/repro_progress.py --once
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/competitor_repro"
LOG = OUT / "run.log"
TASKS = ["mit-5min-1h", "mit-15min-4h", "mit-1h-24h"]
PLAN = [(t, m, s) for t in TASKS for m, seeds in (("persistence", [0]), ("qlgbm_rel", [0]), ("qtcn", [0, 1, 2]))
        for s in seeds]


def finished():
    """(task, model, seed) -> metrics, from repro_summary.json (complete and partial runs)."""
    f = OUT / "repro_summary.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    done = {}
    for t, models in d.get("results", {}).items():
        for m, r in models.items():
            for i, p in enumerate(r["seeds"]):
                done[(t, m, p.get("seed", i))] = p
    for key, seeds in d.get("partial", {}).items():
        t, m = key.split("|")
        for p in seeds:
            done[(t, m, p["seed"])] = p
    return done


def running():
    r = subprocess.run(["pgrep", "-f", "competitor_repro.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def current():
    if not LOG.exists():
        return None
    start = [ln.split() for ln in LOG.read_text().splitlines() if ln.startswith("START ")]
    return start[-1] if start else None


def show():
    done = finished()
    alive = running()
    n = sum(k in done for k in PLAN)
    bar = "#" * int(30 * n / len(PLAN))
    print("\033[2J\033[H", end="")
    print(f"Competitor reproduction   {datetime.now():%H:%M:%S}")
    print(f"process: {'RUNNING' if alive else 'NOT RUNNING'}")
    print(f"progress: [{bar:<30}] {n}/{len(PLAN)} runs\n")
    print(f"{'task':<14}{'model':<12}{'seed':<6}{'MAE kW':>8}{'CRPS':>8}{'cov90':>7}{'minutes':>9}")
    cur = current()
    for t, m, s in PLAN:
        p = done.get((t, m, s))
        if p:
            print(f"{t:<14}{m:<12}{s:<6}{p['mae_kw']:>8.3f}{p['crps_kw']:>8.3f}{p['cov90']:>7.3f}{p['seconds'] / 60:>9.1f}")
        elif alive and cur and cur[1:4] == [t, m, str(s)]:
            t0 = datetime.combine(datetime.now().date(), datetime.strptime(cur[4], "%H:%M:%S").time())
            mins = (datetime.now() - t0).total_seconds() / 60 % 1440
            print(f"{t:<14}{m:<12}{s:<6}{'... running for ' + format(mins, '.0f') + ' min':>32}")
        else:
            print(f"{t:<14}{m:<12}{s:<6}{'waiting':>32}")
    if not alive and n < len(PLAN):
        print("\nThe run stopped before the end. Last log lines:")
        if LOG.exists():
            print("\n".join(LOG.read_text().splitlines()[-5:]))
    if n == len(PLAN):
        print("\nAll runs finished. Table: reports/competitor_repro/repro_table.csv")


if __name__ == "__main__":
    if "--once" in sys.argv:
        show()
    else:
        try:
            while True:
                show()
                time.sleep(20)
        except KeyboardInterrupt:
            pass
