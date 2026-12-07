"""Run one frozen development labeling pass and archive its score and traces."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    project_python = root / ".venv/bin/python"
    python = str(project_python) if project_python.is_file() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    os.execve(python, [python, "-m", "codebench_pipeline.labeling_pass", *sys.argv[1:]], env)
