"""Tum sonuclari tek komutla yeniden uretir: python run_all.py"""
import subprocess
import sys
import time

STEPS = ["heart_baseline.py", "heart_viz.py", "heart_tuning.py", "heart_advanced.py", "heart_threshold.py",
         "heart_models.py", "heart_explain.py", "heart_external.py", "heart_ordinal.py", "heart_final.py"]

for s in STEPS:
    t0 = time.time()
    print(f"\n##### {s}", flush=True)
    r = subprocess.run([sys.executable, "-W", "default", s], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
        sys.exit(f"HATA: {s}")
    print(f"tamam ({time.time() - t0:.0f}s)")
subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
