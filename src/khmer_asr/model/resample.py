"""Streaming sample-rate conversion (band-limited, windowed-sinc), numpy only.

Same design as Kaldi's LinearResample: a low-pass at 99 % of the lower Nyquist frequency,
Hann-windowed, 6 zero crossings each side. Audio can be fed in pieces of any size.
"""
import numpy as np

_ZEROS = 6


class Resampler:
    def __init__(self, rate_in: int, rate_out: int):
        self.rate_in, self.rate_out = int(rate_in), int(rate_out)
        self.cutoff = 0.99 * 0.5 * min(self.rate_in, self.rate_out)
        self.width = _ZEROS / (2.0 * self.cutoff)                 # filter half-width, seconds
        self.half = int(np.ceil(self.width * self.rate_in))        # ... in input samples
        self._buf = np.zeros(0, np.float32)    # input samples not yet fully used
        self._buf_start = 0                    # index of _buf[0] in the whole input
        self._n_in = 0                         # input samples received
        self._n_out = 0                        # output samples produced

    def _weights(self, dt):
        w = 2.0 * self.cutoff * np.sinc(2.0 * self.cutoff * dt)
        w *= 0.5 * (1.0 + np.cos(np.pi * dt / self.width))
        w[np.abs(dt) >= self.width] = 0.0
        return w / self.rate_in

    def _produce(self, last_out: int) -> np.ndarray:
        """Output samples [_n_out, last_out)."""
        if last_out <= self._n_out:
            return np.zeros(0, np.float32)
        k = np.arange(self._n_out, last_out)
        t = k / self.rate_out
        centre = np.floor(t * self.rate_in).astype(np.int64)
        offs = np.arange(-self.half, self.half + 2)
        idx = centre[:, None] + offs[None, :]                          # input indices, whole-stream numbering
        dt = t[:, None] - idx / self.rate_in
        rel = idx - self._buf_start
        ok = (rel >= 0) & (rel < len(self._buf))                       # outside the audio counts as silence
        x = np.where(ok, self._buf[np.clip(rel, 0, max(len(self._buf) - 1, 0))] if len(self._buf) else 0.0, 0.0)
        out = (x * self._weights(dt)).sum(axis=1).astype(np.float32)
        self._n_out = last_out
        keep_from = int(np.floor(self._n_out / self.rate_out * self.rate_in)) - self.half - 1
        drop = max(0, min(keep_from - self._buf_start, len(self._buf)))
        if drop:
            self._buf = self._buf[drop:]
            self._buf_start += drop
        return out

    def feed(self, samples: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate([self._buf, np.asarray(samples, np.float32)])
        self._n_in += len(samples)
        # an output sample is final once every input sample its filter touches has arrived
        ready = int(np.floor((self._n_in - self.half - 2) * self.rate_out / self.rate_in))
        return self._produce(max(ready, self._n_out))

    def flush(self) -> np.ndarray:
        return self._produce(int(np.floor(self._n_in * self.rate_out / self.rate_in)))
