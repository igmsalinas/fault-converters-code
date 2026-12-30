"""Smooth magnitude/phase negatives matched in size to the averaged-model negatives.

Each negative starts from the draw that the physical generator would have made for the
same anchor (same fault mode, same severity). Its change is measured at the encoder input
(standardized real and imaginary parts) in five contiguous frequency bands. The physical
ratio is then discarded and replaced by ``exp(s(f) * (a(f) + j b(f)))``, where ``a`` (log
magnitude) and ``b`` (phase) are independent, zero-mean, smooth random curves of log
frequency and ``s`` is a smooth positive envelope. The five knots of ``s`` are solved so
that the change has the same energy in every band, hence also the same total norm. The
product is formed on the complex response, before standardization.

What is kept: size, distribution over bands, degree of smoothness. What is destroyed: the
relation between magnitude and phase, the sign, and the shape inside each band.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .physics_anomaly import PhysicsAnomalyInjector

#: Contiguous partition of the 100 Hz - 50 kHz sweep: plateau, transition, resonance,
#: inductive slope and ESR region (the regions named in the paper plus the gaps).
BAND_EDGES_HZ: Tuple[float, ...] = (0.0, 400.0, 700.0, 2000.0, 8000.0, np.inf)

#: Correlation length of the random curves, in decades of frequency. Set by
#: ``scripts/run_matched_negative_control.py --design-check`` from the smoothness of the
#: physical ratios alone, before any network was trained.
LENGTH_SCALE_DECADES = 0.25

ENVELOPE_WIDTH_DECADES = 0.20
MAX_LOG_GAIN = np.log(10.0)  # 20 dB
MAX_PHASE = np.pi


class MatchedSmoothInjector:
    """Drop-in negative generator with the size and band energies of the physical one."""

    def __init__(
        self,
        frequencies: np.ndarray,
        scaler: Any,
        converter: Any = None,
        seed: Optional[int] = None,
        length_scale: float = LENGTH_SCALE_DECADES,
        tol: float = 1e-3,
        max_iter: int = 60,
        n_candidates: int = 4,
        max_rounds: int = 25,
    ) -> None:
        self.physical = PhysicsAnomalyInjector(
            frequencies=frequencies, scaler=scaler, converter=converter, seed=seed
        )
        self.scaler = scaler
        self.rng = np.random.default_rng([0 if seed is None else int(seed), 7411])
        self.tol, self.max_iter = float(tol), int(max_iter)
        self.n_candidates, self.max_rounds = int(n_candidates), int(max_rounds)

        f = np.asarray(frequencies, dtype=float).reshape(-1)
        x = np.log10(f)
        self.band = np.digitize(f, BAND_EDGES_HZ[1:-1])
        n_bands = len(BAND_EDGES_HZ) - 1
        self.membership = (self.band[None, :] == np.arange(n_bands)[:, None]).astype(float)
        # Smooth partition of unity over the bands: log s = knots @ basis.
        centers = np.array([x[self.band == k].mean() for k in range(n_bands)])
        basis = np.exp(-0.5 * ((x[None, :] - centers[:, None]) / ENVELOPE_WIDTH_DECADES) ** 2)
        self._basis = basis / basis.sum(axis=0, keepdims=True)
        cov = np.exp(-0.5 * ((x[:, None] - x[None, :]) / float(length_scale)) ** 2)
        val, vec = np.linalg.eigh(cov)
        self._factor = vec * np.sqrt(np.clip(val, 0.0, None))
        self._std = np.asarray(scaler.std_, dtype=float).reshape(-1) + float(scaler.epsilon)
        self.stats: Dict[str, int] = {"draws": 0, "rounds": 0, "unmatched": 0}

    def band_energy(self, delta: np.ndarray) -> np.ndarray:
        """Energy per band of a complex change, in standardized input units."""
        power = (delta.real / self._std[0]) ** 2 + (delta.imag / self._std[1]) ** 2
        return power @ self.membership.T

    def _envelope(self, log_knots: np.ndarray) -> np.ndarray:
        return np.exp(log_knots @ self._basis)

    def match(self, h: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Random smooth change of ``h`` with band energies ``target``."""
        best, best_err = None, np.inf
        goal = np.maximum(target, 1e-12 * target.sum())
        for _ in range(self.max_rounds):
            self.stats["rounds"] += 1
            m, n = self.n_candidates, h.size
            noise = self.rng.standard_normal((2, m, n)) @ self._factor.T
            curve = noise[0] + 1j * noise[1]
            log_knots = np.full((m, goal.size), np.log(0.05))
            for _ in range(self.max_iter):
                exponent = self._envelope(log_knots) * curve
                exponent = np.clip(exponent.real, -20, 20) + 1j * exponent.imag
                delta = h * np.expm1(exponent)
                energy = self.band_energy(delta)
                err = np.max(np.abs(energy / goal - 1.0), axis=1)
                bounded = (np.abs(exponent.real).max(1) <= MAX_LOG_GAIN) & (
                    np.abs(exponent.imag).max(1) <= MAX_PHASE)
                if np.any((err < self.tol) & bounded):
                    break
                log_knots += np.clip(0.5 * np.log(goal / np.maximum(energy, 1e-300)), -1.0, 1.0)
            ok = np.flatnonzero((err < self.tol) & bounded)
            if ok.size:
                return delta[ok[0]], True
            i = int(np.argmin(np.where(bounded, err, np.inf)))
            if bounded[i] and err[i] < best_err:
                best, best_err = delta[i], float(err[i])
        if best is None:
            raise RuntimeError("No bounded smooth perturbation found")
        self.stats["unmatched"] += 1
        return best, False

    def inject(self, data: np.ndarray, *_: Any, **__: Any) -> Tuple[np.ndarray, np.ndarray, str]:
        """Return ``(negative, mask, mode)``; ``mode`` is the physical draw that set the size."""
        negative, mask, mode = self.physical.inject(np.asarray(data, dtype=float))
        anchor = self.scaler.inverse_transform(np.asarray(data, dtype=float)[None])[0]
        faulty = self.scaler.inverse_transform(negative[None])[0]
        h = anchor[:, 0] + 1j * anchor[:, 1]
        target = self.band_energy(faulty[:, 0] + 1j * faulty[:, 1] - h)
        delta, _ok = self.match(h, target)
        self.stats["draws"] += 1
        out = np.stack([(h + delta).real, (h + delta).imag], axis=-1)
        return self.scaler.transform(out[None])[0].astype(data.dtype, copy=False), mask, mode
