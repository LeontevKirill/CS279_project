"""Install Boltz (Boltz-1 and Boltz-2 models) in its own Python 3.12 environment; Boltz does not support Python 3.13."""

import json
from pathlib import Path
import platform
import subprocess
import sys

from .boltz import BOLTZ_VERSION


def install(environment_dir=Path('boltz_env')):
    if platform.system() != 'Linux':
        raise RuntimeError('Boltz setup targets the Linux Colab runtime.')
    environment_dir = Path(environment_dir).resolve()
    marker = environment_dir / 'setup_complete.json'
    if marker.exists():
        print('Boltz setup complete:', json.loads(marker.read_text()))
        return
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    uv = [sys.executable, '-m', 'uv']
    subprocess.run([*uv, 'venv', '--python', '3.12', str(environment_dir)], check=True)
    python = environment_dir / 'bin' / 'python'
    # The cuda extra adds cuEquivariance kernels; the predictor disables them on pre-Ampere GPUs.
    subprocess.run([*uv, 'pip', 'install', '--python', str(python), f'boltz[cuda]=={BOLTZ_VERSION}'], check=True)
    version = subprocess.run([str(python), '-c', 'import importlib.metadata as m; print(m.version("boltz"))'],
                             check=True, capture_output=True, text=True).stdout.strip()
    if version != BOLTZ_VERSION:
        raise RuntimeError(f'Expected Boltz {BOLTZ_VERSION}, found {version}.')
    marker.write_text(json.dumps({'boltz_version': version, 'python': '3.12'}, indent=2))
    print(f'Boltz setup complete: Boltz {version}. Model weights download on the first prediction.')
