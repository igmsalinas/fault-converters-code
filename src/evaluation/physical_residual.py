"""Physics-based healthy-manifold residual anomaly detector using the exact SSA Buck model.

Implements the physical comparator requested during editorial review: for any query
complex frequency response ``H(j*omega)``, solves a bounded nonlinear least-squares
fit against the healthy synchronous-Buck state-space averaged (SSA) plant family
with unknown operating load ``R_out`` and healthy component tolerances, and uses
the minimum weighted complex residual norm as the anomaly score.

All frequency weights and decision thresholds are determined strictly from healthy
training/validation sweeps (zero anomaly labels).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from ..data.physics_anomaly import BuckConverter
from ..data.preprocessor import DataPreprocessor
from .baselines import BaseFeatureDetector

# Parameter order inside optimization vector m (multipliers on nominal BuckConverter)
PARAM_NAMES: Tuple[str, ...] = ("Cout", "Esr_C", "Lout", "Esr_L", "Rds_1", "Rout")

# Exact healthy tolerance bounds from data/buck/component_ranges.json (Table 1)
DEFAULT_HEALTHY_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Cout": (0.80, 1.20),
    "Esr_C": (0.50, 2.00),
    "Lout": (0.80, 1.20),
    "Esr_L": (0.85, 1.40),
    "Rds_1": (1.00, 2.20),
    "Rout": (0.50, 2.00),
}


@dataclass(frozen=True)
class SSAFitResult:
    """Detailed fit diagnostics for a single complex frequency response."""

    score: float
    best_multipliers: Dict[str, float]
    predicted_h: np.ndarray
    nfev: int
    runtime_ms: float


def evaluate_buck_ssa_response(
    multipliers: np.ndarray,
    omega: np.ndarray,
    base: BuckConverter,
) -> np.ndarray:
    """Evaluate exact parasitic-drop SSA ``G_vd(j*omega)`` for a 6-multiplier vector.

    Parameter order: ``[Cout, Esr_C, Lout, Esr_L, Rds_1, Rout]``.
    Matches :meth:`BuckConverter.transfer_function` with ``include_parasitic_drop=True``.
    """
    m_c, m_rc, m_l, m_rl, m_r1, m_r = (
        float(multipliers[0]),
        float(multipliers[1]),
        float(multipliers[2]),
        float(multipliers[3]),
        float(multipliers[4]),
        float(multipliers[5]),
    )
    C = max(m_c * base.capacitance, 1e-15)
    rc = max(m_rc * base.esr_cap, 0.0)
    L = max(m_l * base.inductance, 1e-15)
    rl = max(m_rl * base.esr_ind, 0.0)
    r1 = max(m_r1 * base.rds, 0.0)
    r2 = max(base.effective_rds_low, 0.0)
    R = max(m_r * base.load, 1e-9)
    d = float(np.clip(base.duty, 0.0, 1.0))
    vin = float(base.vin)

    rs = rl + d * r1 + (1.0 - d) * r2
    a = R + rs
    il = d * vin / a
    veff = vin - il * (r1 - r2)

    jw = 1j * omega
    w2 = omega * omega
    num = veff * R * (1.0 + jw * (C * rc))
    den = (a - w2 * L * C * (R + rc)) + jw * (L + C * (rs * (R + rc) + R * rc))
    return num / den


def evaluate_buck_ssa_with_jacobian(
    multipliers: np.ndarray,
    omega: np.ndarray,
    base: BuckConverter,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate ``G_vd(j*omega)`` and its exact complex Jacobian w.r.t. the 6 multipliers.

    Returns:
        Tuple ``(h, jac)`` with shapes ``(N_f,)`` and ``(N_f, 6)`` (complex128).
    """
    m_c, m_rc, m_l, m_rl, m_r1, m_r = (
        float(multipliers[0]),
        float(multipliers[1]),
        float(multipliers[2]),
        float(multipliers[3]),
        float(multipliers[4]),
        float(multipliers[5]),
    )
    c0 = float(base.capacitance)
    rc0 = float(base.esr_cap)
    l0 = float(base.inductance)
    rl0 = float(base.esr_ind)
    r10 = float(base.rds)
    r0 = float(base.load)

    C = max(m_c * c0, 1e-15)
    rc = max(m_rc * rc0, 0.0)
    L = max(m_l * l0, 1e-15)
    rl = max(m_rl * rl0, 0.0)
    r1 = max(m_r1 * r10, 0.0)
    r2 = max(base.effective_rds_low, 0.0)
    R = max(m_r * r0, 1e-9)
    d = float(np.clip(base.duty, 0.0, 1.0))
    vin = float(base.vin)

    rs = rl + d * r1 + (1.0 - d) * r2
    a = R + rs
    il = d * vin / a
    dr = r1 - r2
    veff = vin - il * dr

    jw = 1j * omega
    w2 = omega * omega
    zero_factor = 1.0 + jw * (C * rc)
    num = veff * R * zero_factor
    den = (a - w2 * L * C * (R + rc)) + jw * (L + C * (rs * (R + rc) + R * rc))
    h = num / den
    inv_den = 1.0 / den

    # Quotient rule: d(N/D)/dp = (dN/dp - h * dD/dp) / D
    jac = np.empty((omega.shape[0], 6), dtype=np.complex128)

    # 0: Cout
    dN_dC = veff * R * (jw * rc)
    dD_dC = -w2 * L * (R + rc) + jw * (rs * (R + rc) + R * rc)
    jac[:, 0] = c0 * (dN_dC - h * dD_dC) * inv_den

    # 1: Esr_C
    dN_drc = veff * R * (jw * C)
    dD_drc = -w2 * L * C + jw * C * (rs + R)
    jac[:, 1] = rc0 * (dN_drc - h * dD_drc) * inv_den

    # 2: Lout
    dD_dL = -w2 * C * (R + rc) + jw
    jac[:, 2] = l0 * (-h * dD_dL) * inv_den

    # 3: Esr_L
    dveff_drl = (il / a) * dr
    dN_drl = dveff_drl * R * zero_factor
    dD_drl = 1.0 + jw * C * (R + rc)
    jac[:, 3] = rl0 * (dN_drl - h * dD_drl) * inv_den

    # 4: Rds_1
    dveff_dr1 = -il + (d * il / a) * dr
    dN_dr1 = dveff_dr1 * R * zero_factor
    dD_dr1 = d * (1.0 + jw * C * (R + rc))
    jac[:, 4] = r10 * (dN_dr1 - h * dD_dr1) * inv_den

    # 5: Rout
    dveff_dR = (il / a) * dr
    dN_dR = (veff + R * dveff_dR) * zero_factor
    dD_dR = (1.0 - w2 * L * C) + jw * C * (rs + rc)
    jac[:, 5] = r0 * (dN_dR - h * dD_dR) * inv_den

    return h, jac


class SSAManifoldResidualDetector(BaseFeatureDetector):
    """Healthy-manifold physical residual detector based on exact Buck SSA fitting.

    Fits each measured complex transfer function ``H(j*omega)`` onto the bounded
    healthy plant family ``G_vd(j*omega; theta, R)`` with unknown load ``R`` and
    returns the minimum weighted RMS residual norm as the anomaly score.

    Weighting strategies (all computed strictly from healthy training sweeps):
    - ``"healthy_rms"``: per-frequency weight ``1 / RMS_train(|H(j*omega_k)|)``
      (Gauss-Markov variance-stabilizing weight for multiplicative polar FRA jitter,
      giving balanced sensitivity across DC, LC resonance, and high-frequency ESR zero).
    - ``"uniform"``: constant frequency weight ``1 / RMS_train(|H|)`` (global complex L2).
    - ``"healthy_bin_std"``: per-(frequency, Re/Im) weight ``1 / std_train(X_{k,c})``.
    """

    VALID_WEIGHTINGS = ("healthy_rms", "uniform", "healthy_bin_std")

    def __init__(
        self,
        frequencies: np.ndarray,
        converter: Optional[BuckConverter] = None,
        healthy_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        preprocessor: Optional[DataPreprocessor] = None,
        weighting: str = "healthy_rms",
        load_starts: Sequence[float] = (0.65, 1.0, 1.65),
        max_nfev: int = 80,
        ftol: float = 1e-8,
        xtol: float = 1e-8,
    ) -> None:
        super().__init__()
        if weighting not in self.VALID_WEIGHTINGS:
            raise ValueError(
                f"Invalid weighting {weighting!r}; expected one of {self.VALID_WEIGHTINGS}"
            )
        self.frequencies = np.asarray(frequencies, dtype=np.float64)
        if self.frequencies.ndim != 1 or self.frequencies.size == 0:
            raise ValueError("frequencies must be a non-empty 1-D array in Hz")
        self.omega = 2.0 * np.pi * self.frequencies
        self.converter = (
            converter
            if converter is not None
            else BuckConverter(include_parasitic_drop=True, rds_low=0.0)
        )
        bounds_map = dict(DEFAULT_HEALTHY_BOUNDS)
        if healthy_bounds is not None:
            for key, val in healthy_bounds.items():
                if key not in bounds_map:
                    raise ValueError(f"Unknown parameter {key!r} in healthy_bounds")
                lo, hi = float(val[0]), float(val[1])
                if lo > hi:
                    raise ValueError(f"Lower bound > upper bound for {key}: ({lo}, {hi})")
                bounds_map[key] = (lo, hi)
        self.healthy_bounds = bounds_map
        self.preprocessor = preprocessor
        self.weighting = weighting
        self.load_starts = tuple(float(x) for x in load_starts)
        self.max_nfev = int(max_nfev)
        self.ftol = float(ftol)
        self.xtol = float(xtol)

        self._lb = np.array([self.healthy_bounds[k][0] for k in PARAM_NAMES], dtype=np.float64)
        self._ub = np.array([self.healthy_bounds[k][1] for k in PARAM_NAMES], dtype=np.float64)
        self._weights_re: Optional[np.ndarray] = None
        self._weights_im: Optional[np.ndarray] = None
        self._norm_scale: float = 1.0

    def _to_complex_spectra(self, X_flat: np.ndarray) -> np.ndarray:
        n_f = self.frequencies.size
        expected_dim = 2 * n_f
        if X_flat.shape[1] != expected_dim:
            raise ValueError(
                f"Expected flattened feature dim {expected_dim} (= 2 * {n_f}), got {X_flat.shape[1]}"
            )
        arr = X_flat.reshape(X_flat.shape[0], n_f, 2)
        if self.preprocessor is not None:
            arr = np.asarray(self.preprocessor.inverse_transform(arr), dtype=np.float64)
        return arr[:, :, 0] + 1j * arr[:, :, 1]

    def _fit_flat(self, X: np.ndarray) -> None:
        h_train = self._to_complex_spectra(X)  # (N, N_f) complex
        n_f = self.frequencies.size
        eps = 1e-9

        if self.weighting == "healthy_rms":
            rms_per_freq = np.sqrt(np.mean(np.abs(h_train) ** 2, axis=0))
            w = 1.0 / np.maximum(rms_per_freq, eps)
            self._weights_re = w
            self._weights_im = w
        elif self.weighting == "uniform":
            global_rms = float(np.sqrt(np.mean(np.abs(h_train) ** 2)))
            w = np.full(n_f, 1.0 / max(global_rms, eps), dtype=np.float64)
            self._weights_re = w
            self._weights_im = w
        else:  # "healthy_bin_std"
            re_std = np.std(h_train.real, axis=0)
            im_std = np.std(h_train.imag, axis=0)
            self._weights_re = 1.0 / np.maximum(re_std, eps)
            self._weights_im = 1.0 / np.maximum(im_std, eps)

        self._norm_scale = float(np.sqrt(2.0 * n_f))

    def _initial_guesses(self) -> List[np.ndarray]:
        mid = 0.5 * (self._lb + self._ub)
        # Prefer nominal 1.0 clipped to box for non-load parameters
        base_init = np.clip(np.ones(len(PARAM_NAMES), dtype=np.float64), self._lb, self._ub)
        r_lo, r_hi = self._lb[5], self._ub[5]
        starts: List[np.ndarray] = []
        seen_r: List[float] = []
        for r_cand in self.load_starts:
            r_clipped = float(np.clip(r_cand, r_lo + 1e-6, r_hi - 1e-6))
            if any(abs(r_clipped - prev) < 1e-4 for prev in seen_r):
                continue
            seen_r.append(r_clipped)
            x0 = base_init.copy()
            x0[5] = r_clipped
            starts.append(x0)
        if not starts:
            starts.append(mid)
        return starts

    def fit_sweep(self, h_obs: np.ndarray) -> SSAFitResult:
        """Solve bounded multi-start NLLS fit for a single complex spectrum ``H(j*omega)``."""
        if not self._is_fitted or self._weights_re is None or self._weights_im is None:
            raise RuntimeError("Detector must be fitted before calling fit_sweep()")

        t0 = time.perf_counter()
        w_re = self._weights_re
        w_im = self._weights_im
        obs_re = h_obs.real
        obs_im = h_obs.imag
        n_f = self.frequencies.size

        def residual_fn(m: np.ndarray) -> np.ndarray:
            h_mod = evaluate_buck_ssa_response(m, self.omega, self.converter)
            res = np.empty(2 * n_f, dtype=np.float64)
            res[:n_f] = (h_mod.real - obs_re) * w_re
            res[n_f:] = (h_mod.imag - obs_im) * w_im
            return res

        def jacobian_fn(m: np.ndarray) -> np.ndarray:
            _, jac_c = evaluate_buck_ssa_with_jacobian(m, self.omega, self.converter)
            jac = np.empty((2 * n_f, 6), dtype=np.float64)
            jac[:n_f, :] = jac_c.real * w_re[:, None]
            jac[n_f:, :] = jac_c.imag * w_im[:, None]
            return jac

        best_cost = np.inf
        best_x: Optional[np.ndarray] = None
        total_nfev = 0

        for x0 in self._initial_guesses():
            opt = least_squares(
                residual_fn,
                x0=x0,
                jac=jacobian_fn,
                bounds=(self._lb, self._ub),
                method="trf",
                ftol=self.ftol,
                xtol=self.xtol,
                max_nfev=self.max_nfev,
            )
            total_nfev += int(opt.nfev)
            if opt.cost < best_cost:
                best_cost = float(opt.cost)
                best_x = np.asarray(opt.x, dtype=np.float64)
                # Early exit if fit already matches to machine/physical precision
                if best_cost < 1e-12:
                    break

        assert best_x is not None
        h_pred = evaluate_buck_ssa_response(best_x, self.omega, self.converter)
        # least_squares cost = 0.5 * ||res||_2^2 -> RMS residual = sqrt(2 * cost) / sqrt(2 * N_f)
        rms_score = float(np.sqrt(max(2.0 * best_cost, 0.0)) / self._norm_scale)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SSAFitResult(
            score=rms_score,
            best_multipliers={name: float(best_x[i]) for i, name in enumerate(PARAM_NAMES)},
            predicted_h=h_pred,
            nfev=total_nfev,
            runtime_ms=elapsed_ms,
        )

    def score_with_details(self, data: np.ndarray) -> List[SSAFitResult]:
        """Return detailed fit diagnostics for every sweep in ``data``."""
        if not self._is_fitted:
            raise RuntimeError("Detector must be fitted before scoring")
        h_batch = self._to_complex_spectra(self._flatten(data))
        return [self.fit_sweep(h_batch[i]) for i in range(h_batch.shape[0])]

    def _score_flat(self, X: np.ndarray) -> np.ndarray:
        h_batch = self._to_complex_spectra(X)
        scores = np.empty(h_batch.shape[0], dtype=np.float64)
        for i in range(h_batch.shape[0]):
            scores[i] = self.fit_sweep(h_batch[i]).score
        return scores


def wilson_confidence_interval(
    k: int,
    n: int,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Compute the two-sided Wilson score confidence interval for proportion ``k / n``."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = float(k) / float(n)
    z = float(norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (float(max(0.0, center - half_width)), float(min(1.0, center + half_width)))


def compute_matched_fpr_recall(
    healthy_scores: np.ndarray,
    fault_scores: np.ndarray,
    target_fpr: float = 0.05,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute recall at a matched empirical healthy false-positive rate with Wilson CIs."""
    h = np.asarray(healthy_scores, dtype=np.float64)
    f = np.asarray(fault_scores, dtype=np.float64)
    if h.size == 0 or f.size == 0:
        raise ValueError("Both healthy_scores and fault_scores must be non-empty")
    pct = 100.0 * (1.0 - float(target_fpr))
    threshold = float(np.percentile(h, pct))
    fp = int(np.sum(h > threshold))
    tp = int(np.sum(f > threshold))
    achieved_fpr = fp / float(h.size)
    recall = tp / float(f.size)
    ci_lo, ci_hi = wilson_confidence_interval(tp, int(f.size), alpha=alpha)
    fpr_lo, fpr_hi = wilson_confidence_interval(fp, int(h.size), alpha=alpha)
    return {
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "fp": float(fp),
        "n_healthy": float(h.size),
        "achieved_fpr": float(achieved_fpr),
        "fpr_ci_low": fpr_lo,
        "fpr_ci_high": fpr_hi,
        "tp": float(tp),
        "n_fault": float(f.size),
        "recall": float(recall),
        "ci_low": ci_lo,
        "ci_high": ci_hi,
    }
