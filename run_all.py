import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
STEPS = [
    ("Download dataset", "src/download_data.py"),
    ("Clean and aggregate", "src/preprocess.py"),
    ("Build features", "src/features.py"),
    ("Baseline model", "src/baseline.py"),
    ("Train proposed models", "src/train.py"),
    ("Ablation study", "src/ablation.py"),
    ("Quantile check", "src/quantile_check.py"),
    ("SHAP explanations", "src/explain.py"),
    ("Build database", "src/build_db.py"),
    ("Run tests", "src/check_project.py"),
]

args = sys.argv[1:]
env = dict(os.environ)
if "--quick" in args:
    env["N_TRIALS"] = "5"
    print("QUICK MODE: 5 tuning trials. Do not use these numbers in your report.\n")
steps = STEPS[1:] if "--skip-download" in args else STEPS

t0 = time.time()
for i, (name, script) in enumerate(steps, 1):
    print(f"\n[{i}/{len(steps)}] {name}  ({script})")
    t = time.time()
    r = subprocess.run([sys.executable, script], cwd=BASE, env=env)
    if r.returncode != 0:
        print(f"\nSTOPPED: '{name}' failed. Fix it and run again.")
        sys.exit(r.returncode)
    print(f"   done in {time.time() - t:.0f}s")

print(f"\nAll {len(steps)} steps finished in {(time.time() - t0) / 60:.1f} minutes.")
print("Start the dashboard with:  python -m streamlit run app\\app.py")