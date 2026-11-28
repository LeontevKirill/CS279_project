"""Report AF3 progress from inside its compiled recycle and diffusion loops.

AF3 compiles each prediction into one GPU program, so Python normally hears
nothing until it finishes. Here AF3's own loop calls (the trunk recycle
`hk.fori_loop` in `alphafold3.model.model` and the diffusion `hk.scan` in
`alphafold3.model.network.diffusion_head`) are wrapped so that each finished
iteration sends a `jax.debug.callback` to the host. AF3 files are not edited and
the computed values are unchanged; each callback reads back one number only to
run after that iteration's work.
"""

import time


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02d}m {seconds:02d}s' if hours else f'{minutes}m {seconds:02d}s'


class ProgressReporter:
    """Turns loop callbacks into log lines with the time per step and a remaining-time estimate."""

    def __init__(self, emit=None, diffusion_interval: float = 0.1, clock=time.monotonic):
        self.emit = emit or (lambda line: print(line, flush=True))
        self.diffusion_interval = diffusion_interval
        self.clock = clock
        self._phase = None
        self._phase_times = []
        self._diffusion_steps = 0

    def _line(self, label, done, total):
        now = self.clock()
        self._phase_times.append(now)
        text = f'AF3 progress: {label} {done}/{total} at {time.strftime("%H:%M:%S")}'
        if len(self._phase_times) >= 2:
            # The first iteration of a phase has no start time; average the later intervals.
            mean = (now - self._phase_times[0]) / (len(self._phase_times) - 1)
            text += f' ({_duration(mean)} per {label.split()[-1]}, about {_duration(mean * (total - done))} left)'
        self.emit(text)

    def _start_phase(self, phase):
        if self._phase != phase:
            self._phase, self._phase_times, self._diffusion_steps = phase, [], 0

    def trunk_pass(self, index, total):
        index = int(index)
        if index == 0:
            self._phase = None  # A new seed or prediction starts with trunk pass 1.
        self._start_phase('trunk')
        self._line('trunk pass', index + 1, total)

    def diffusion_step(self, total):
        self._start_phase('diffusion')
        self._diffusion_steps += 1
        interval = max(1, round(total * self.diffusion_interval))
        if self._diffusion_steps % interval == 0 or self._diffusion_steps == total:
            done = self._diffusion_steps
            # Only reported steps are timed, so scale the estimate to the reporting interval.
            now = self.clock()
            self._phase_times.append(now)
            text = f'AF3 progress: diffusion step {done}/{total} at {time.strftime("%H:%M:%S")}'
            if len(self._phase_times) >= 2:
                per_step = (now - self._phase_times[0]) / (done - interval)
                text += f' ({_duration(per_step * interval)} per {interval} steps, about {_duration(per_step * (total - done))} left)'
            self.emit(text)


class _HaikuWithOverrides:
    """Delegates to the haiku module except for the overridden loop functions."""

    def __init__(self, base, **overrides):
        self._base = base
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _probe(tree):
    """One floating-point value from a loop result, so the callback waits for that iteration."""
    import jax
    import jax.numpy as jnp

    for leaf in jax.tree.leaves(tree):
        if hasattr(leaf, 'dtype') and jnp.issubdtype(leaf.dtype, jnp.floating) and leaf.size:
            return leaf.reshape(-1)[0]
    raise ValueError('AF3 progress: the loop result has no floating-point value to wait on.')


def install(reporter: ProgressReporter | None = None) -> ProgressReporter:
    """Wrap AF3's recycle and diffusion loops. Call before the model is built."""
    import haiku as hk
    import jax
    from alphafold3.model import model as model_module
    from alphafold3.model.network import diffusion_head

    reporter = reporter or ProgressReporter()

    def fori_loop(lower, upper, body_fun, init_val, **kwargs):
        lower, upper = int(lower), int(upper)

        def body(index, carry):
            result = body_fun(index, carry)
            jax.debug.callback(lambda i, _: reporter.trunk_pass(int(i) - lower, upper - lower),
                               index, _probe(result))
            return result

        return hk.fori_loop(lower, upper, body, init_val, **kwargs)

    def scan(f, init, xs=None, length=None, **kwargs):
        total = int(length if xs is None else jax.tree.leaves(xs)[0].shape[0])

        def step(carry, x):
            carry, output = f(carry, x)
            jax.debug.callback(lambda _: reporter.diffusion_step(total), _probe(carry))
            return carry, output

        return hk.scan(step, init, xs, length=length, **kwargs)

    model_module.hk = _HaikuWithOverrides(hk, fori_loop=fori_loop)
    diffusion_head.hk = _HaikuWithOverrides(hk, scan=scan)
    return reporter
