"""Run all of Version B in order (about 3 minutes)."""
import subprocess, sys
from pathlib import Path
src = Path(__file__).parent
for script in ["prepare.py", "evaluate.py", "plots.py", "write_paper.py", "make_poster.py"]:
    print(f"--> {script}", flush=True)
    subprocess.run([sys.executable, script], cwd=src, check=True)
