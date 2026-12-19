"""Run the whole analysis: features -> experiments -> figures -> paper -> poster (about 15 minutes on a laptop)."""
import subprocess, sys, pathlib
here = pathlib.Path(__file__).parent
for step in ("extract_features.py", "run_experiments.py", "make_figures.py", "build_paper.py", "build_poster.py"):
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, str(here / step)], check=True, cwd=here)
