"""Write a one-line .pth file into the active venv so tau2 worker subprocesses register our agent.
Run once after installing: `python -m govagent.install_hook`."""
import site
from pathlib import Path

target = Path(site.getsitepackages()[0]) / "govagent_autoload.pth"
target.write_text("import govagent._autoload\n")
print(f"wrote {target}")
