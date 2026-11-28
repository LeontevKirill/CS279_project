"""AF3 progress callbacks report every loop iteration and leave results unchanged."""

import pytest

from gpcr_pipeline.af3_progress import ProgressReporter


def test_reporter_estimates_remaining_time():
    times = iter([0.0, 10.0, 20.0])
    lines = []
    reporter = ProgressReporter(emit=lines.append, clock=lambda: next(times))
    for index in range(3):
        reporter.trunk_pass(index, 11)
    assert lines[0].startswith('AF3 progress: trunk pass 1/11')
    assert lines[2].endswith('(0m 10s per pass, about 1m 20s left)')


def test_diffusion_reports_every_tenth_of_the_steps():
    lines = []
    reporter = ProgressReporter(emit=lines.append, clock=iter(range(100)).__next__)
    for _ in range(20):
        reporter.diffusion_step(20)
    assert [line.split(' at ')[0] for line in lines] == [
        f'AF3 progress: diffusion step {step}/20' for step in range(2, 21, 2)]


def test_wrapped_af3_loops_report_and_keep_results():
    pytest.importorskip('alphafold3')
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import numpy as np
    from absl import flags
    from alphafold3.model import model as model_module
    from alphafold3.model.network import diffusion_head
    from gpcr_pipeline.af3_progress import install

    flags.FLAGS(['af3_progress_test'])
    original_model_hk, original_diffusion_hk = model_module.hk, diffusion_head.hk
    events = []

    class Recorder(ProgressReporter):
        def trunk_pass(self, index, total):
            events.append(('trunk', int(index), total))

        def diffusion_step(self, total):
            events.append(('diffusion', total))

    def loops(x):
        weight = hk.get_parameter('w', (3,), init=hk.initializers.Constant(0.5))
        trunk = model_module.hk.fori_loop(0, 4, lambda i, c: c * weight + i, x)
        result, _ = diffusion_head.hk.scan(lambda c, s: (c + s * weight, c), trunk, jnp.arange(5.0))
        return result

    try:
        expected_model = hk.without_apply_rng(hk.transform(loops))
        x = jnp.ones(3)
        parameters = expected_model.init(jax.random.key(0), x)
        expected = jax.jit(expected_model.apply)(parameters, x)
        install(Recorder())
        wrapped = hk.without_apply_rng(hk.transform(loops))
        result = jax.jit(wrapped.apply)(parameters, x)
        jax.effects_barrier()
    finally:
        model_module.hk, diffusion_head.hk = original_model_hk, original_diffusion_hk
    np.testing.assert_allclose(result, expected)
    assert sorted(e for e in events if e[0] == 'trunk') == [('trunk', i, 4) for i in range(4)]
    assert [e for e in events if e[0] == 'diffusion'] == [('diffusion', 5)] * 5
