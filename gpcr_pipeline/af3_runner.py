"""Launch the pinned AF3 runner with bounded pair-activation memory."""

import argparse
from functools import wraps
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

# AF3's own switch point: inputs above this size already use 32-row attention chunks.
AF3_LARGE_INPUT_TOKENS = 1536
AF3_LARGE_INPUT_ATTENTION_CHUNK = 32


def attention_chunk_spec(chunk_size: int) -> tuple[tuple[int | None, int], ...]:
    """Cap AF3's 128-row triangle-attention chunks; never exceed AF3's large-input value."""
    return ((AF3_LARGE_INPUT_TOKENS, chunk_size),
            (None, min(chunk_size, AF3_LARGE_INPUT_ATTENTION_CHUNK)))


def configure_memory(runner: ModuleType, transition_shard_size: int, attention_chunk_size: int) -> None:
    """Use AF3's native sharding and chunking without changing the model or its inputs."""
    if transition_shard_size < 1:
        raise ValueError('Pair-transition shard size must be positive.')
    if attention_chunk_size < 1:
        raise ValueError('Pair-attention chunk size must be positive.')
    make_model_config = runner.make_model_config

    @wraps(make_model_config)
    def configured_model(**kwargs):
        config = make_model_config(**kwargs)
        config.global_config.pair_transition_shard_spec = ((None, transition_shard_size),)
        config.global_config.pair_attention_chunk_size = attention_chunk_spec(attention_chunk_size)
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
    parser.add_argument('--pair-attention-chunk-size', type=int, required=True)
    options, runner_arguments = parser.parse_known_args()
    if options.pair_transition_shard_size < 1:
        parser.error('--pair-transition-shard-size must be positive')
    if options.pair_attention_chunk_size < 1:
        parser.error('--pair-attention-chunk-size must be positive')
    runner = load_runner(options.runner_path)
    configure_memory(runner, options.pair_transition_shard_size, options.pair_attention_chunk_size)
    print(f'AF3 pair-transition block size: {options.pair_transition_shard_size}', flush=True)
    print(f'AF3 pair-attention chunk spec: {attention_chunk_spec(options.pair_attention_chunk_size)}', flush=True)
    print(f'XLA_CLIENT_MEM_FRACTION: {os.environ.get("XLA_CLIENT_MEM_FRACTION", "JAX default")}', flush=True)
    from .af3_progress import install as install_progress
    try:
        install_progress()
        print('AF3 progress reporting: trunk passes and every 10% of diffusion steps.', flush=True)
    except ImportError as error:  # Progress lines only; predictions do not depend on them.
        print(f'AF3 progress reporting unavailable: {error}', flush=True)
    sys.argv = [str(options.runner_path), *runner_arguments]
    runner.run()


if __name__ == '__main__':
    main()
