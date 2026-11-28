"""Launch the pinned AF3 runner with bounded pair-transition memory."""

import argparse
from functools import wraps
import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def configure_pair_transition(runner: ModuleType, shard_size: int) -> None:
    """Use AF3's native sharding without changing the model or its inputs."""
    if shard_size < 1:
        raise ValueError('Pair-transition shard size must be positive.')
    make_model_config = runner.make_model_config

    @wraps(make_model_config)
    def configured_model(**kwargs):
        config = make_model_config(**kwargs)
        config.global_config.pair_transition_shard_spec = ((None, shard_size),)
        return config

    runner.make_model_config = configured_model


def load_runner(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location('gpcr_af3_runtime', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load AF3 runner: {path}')
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--runner-path', type=Path, required=True)
    parser.add_argument('--pair-transition-shard-size', type=int, required=True)
    options, runner_arguments = parser.parse_known_args()
    if options.pair_transition_shard_size < 1:
        parser.error('--pair-transition-shard-size must be positive')
    runner = load_runner(options.runner_path)
    configure_pair_transition(runner, options.pair_transition_shard_size)
    print(f'AF3 pair-transition block size: {options.pair_transition_shard_size}', flush=True)
    sys.argv = [str(options.runner_path), *runner_arguments]
    runner.run()


if __name__ == '__main__':
    main()
