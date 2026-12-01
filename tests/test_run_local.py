"""Local multi-GPU runner and the AF3 attention choice."""

import importlib.util
from pathlib import Path

from gpcr_pipeline.af3 import AlphaFold3
from gpcr_pipeline.models import PipelineSettings

ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    spec = importlib.util.spec_from_file_location('run_local', ROOT / 'scripts' / 'run_local.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tasks_run_on_all_gpus_and_failures_are_reported(tmp_path, monkeypatch):
    runner = load_runner()
    fake = tmp_path / 'fake_pipeline.py'
    # Task 2 fails; each task records which GPU it saw.
    fake.write_text('import os, sys\n'
                    'index = sys.argv[sys.argv.index("--index") + 1]\n'
                    'print("gpu", os.environ["CUDA_VISIBLE_DEVICES"])\n'
                    'sys.exit(3 if index == "2" else 0)\n')
    monkeypatch.setattr(runner, 'SCRIPT', fake)
    tasks = [{'task': i, 'case': f'case{i // 2}', 'predictor': ['AF3', 'Boltz-1'][i % 2]} for i in range(4)]
    results = runner.run_tasks(tmp_path, tmp_path, tasks, ['0', '1'])
    assert results == {0: 0, 1: 0, 2: 3, 3: 0}
    seen = {(tmp_path / 'logs' / f'task_{i}.log').read_text().split()[1] for i in range(4)}
    assert seen == {'0', '1'}


def test_af3_uses_flash_attention_only_on_a100_and_h100(tmp_path):
    predictor = AlphaFold3(tmp_path, tmp_path, PipelineSettings())
    assert [predictor.attention_implementation(c) for c in (7.5, 8.0, 8.6, 8.9, 9.0, 10.0)] == [
        'xla', 'triton', 'xla', 'xla', 'triton', 'xla']
    forced = AlphaFold3(tmp_path, tmp_path, PipelineSettings(af3_attention='xla'))
    assert forced.attention_implementation(8.0) == 'xla'
