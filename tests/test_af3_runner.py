"""Check runner argument forwarding and AF3's sharded transition calculation."""

import json
import subprocess
import sys
from types import ModuleType

import pytest

from gpcr_pipeline.af3_runner import configure_pair_transition


def test_runner_forwards_flags_and_applies_memory_setting(tmp_path):
    runner_path = tmp_path / 'runner.py'
    output = tmp_path / 'configuration.json'
    runner_path.write_text('''
import json
import sys
from types import SimpleNamespace

def make_model_config(**kwargs):
    return SimpleNamespace(global_config=SimpleNamespace(), options=kwargs)

def run():
    config = make_model_config(num_recycles=10, num_diffusion_samples=5)
    with open(sys.argv[1], 'w') as handle:
        json.dump(dict(shards=config.global_config.pair_transition_shard_spec,
                       options=config.options, arguments=sys.argv[2:]), handle)
''')
    subprocess.run([
        sys.executable, '-m', 'gpcr_pipeline.af3_runner',
        f'--runner-path={runner_path}', '--pair-transition-shard-size=512',
        str(output), '--norun_data_pipeline', '--flash_attention_implementation=xla',
    ], check=True, capture_output=True, text=True)
    saved = json.loads(output.read_text())
    assert saved == {
        'shards': [[None, 512]],
        'options': {'num_recycles': 10, 'num_diffusion_samples': 5},
        'arguments': ['--norun_data_pipeline', '--flash_attention_implementation=xla'],
    }


def test_native_sharding_preserves_transition_output():
    pytest.importorskip('alphafold3')
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import numpy as np
    from absl import flags
    from alphafold3.model import model_config
    from alphafold3.model.components import mapping
    from alphafold3.model.network import modules
    from types import SimpleNamespace

    # Tokamax uses Abseil flags; do not pass pytest's arguments to its parser.
    flags.FLAGS(['af3_transition_test'])
    runner = ModuleType('test_runner')
    runner.make_model_config = lambda: SimpleNamespace(
        global_config=model_config.GlobalConfig(final_init='linear'))
    configure_pair_transition(runner, 8)
    global_config = runner.make_model_config().global_config

    def transition(x, sharded):
        block = modules.TransitionBlock(
            modules.TransitionBlock.Config(), global_config, name='pair_transition')
        if sharded:
            block = mapping.sharded_apply(
                block, modules.get_shard_size(x.shape[0], global_config.pair_transition_shard_spec))
        return block(x)

    model = hk.without_apply_rng(hk.transform(transition))
    x = jax.random.normal(jax.random.key(1), (24, 24, 8), dtype=jnp.float32)
    parameters = model.init(jax.random.key(2), x, False)
    full = jax.jit(lambda x: model.apply(parameters, x, False))(x)
    sharded = jax.jit(lambda x: model.apply(parameters, x, True))(x)
    assert np.max(np.abs(full)) > 0
    np.testing.assert_allclose(sharded, full, rtol=1e-5, atol=1e-5)
