"""Install the class notebook's pinned AF3 build in a Linux Colab runtime."""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import requests


VERSION = '3.1.5'
WEIGHTS_URL = 'https://storage.googleapis.com/alphafold3/af3.bin.zst'


def download(url: str, path: Path):
    temporary = path.with_suffix(path.suffix + '.part')
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temporary.open('wb') as handle:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                handle.write(chunk)
                digest.update(chunk)
    temporary.replace(path)
    return digest.hexdigest()


def install(runtime_dir=Path('af3_runtime'), weights_dir=Path('af3_native_weights'), require_gpu=True):
    """Install the AF3 build and weights. require_gpu=False installs on a CPU node (e.g. FarmShare setup)."""
    if platform.system() != 'Linux' or sys.version_info[:2] != (3, 13):
        raise RuntimeError('The class AF3 wheel requires Linux and Python 3.13. Use a matching Colab runtime.')
    if require_gpu:
        subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], check=True)
    runtime_dir, weights_dir = Path(runtime_dir).resolve(), Path(weights_dir).resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    marker = runtime_dir / 'setup_complete.json'
    if not marker.exists():
        subprocess.run([sys.executable, '-m', 'pip', 'install',
                        'jax[cuda12]==0.10.1', 'dm-haiku==0.0.17', 'rdkit==2025.9.4',
                        'zstandard', 'tokamax==0.0.11'], check=True)
        wheel = (f'https://github.com/sokrypton/alphafold3/releases/download/v{VERSION}/'
                 f'alphafold3_open-{VERSION}-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', wheel], check=True)
        script_hash = download(f'https://raw.githubusercontent.com/sokrypton/alphafold3/v{VERSION}/run_alphafold.py',
                               runtime_dir / 'run_alphafold.py')
        subprocess.run(['build_data'], check=True)
        # Same compatibility patch as the class notebook. Keep XLA on consumer GPUs.
        import tokamax
        gpu_utils = Path(tokamax.__file__).parent / '_src' / 'gpu_utils.py'
        source = gpu_utils.read_text()
        old = 'return float(device.compute_capability) >= 8.0'
        new = ('cc = float(device.compute_capability)\n'
               '  return cc == 8.0 or cc >= 9.0  # consumer GPUs use XLA')
        if old in source:
            gpu_utils.write_text(source.replace(old, new))
        elif new not in source:
            raise RuntimeError('The pinned tokamax compatibility patch no longer matches.')
        marker.write_text(json.dumps({'af3_fork_version': VERSION, 'runner_sha256': script_hash}, indent=2))
    weights = weights_dir / 'af3.bin.zst'
    if not weights.exists():
        print('Downloading official AlphaFold 3 weights.', flush=True)
        digest = download(WEIGHTS_URL, weights)
        weights.with_suffix('.sha256').write_text(digest)
    if weights.stat().st_size < 1_000_000:
        raise RuntimeError('AF3 weights are incomplete. Remove the incomplete file and rerun setup.')
    print('AF3 setup complete: official AF3 weights, MSA and explicit templates.')
