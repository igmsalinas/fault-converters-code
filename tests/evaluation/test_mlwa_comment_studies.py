"""Tests for the helpers behind the two MLWA comment studies.

Only small synthetic buck responses are used. The network test trains for two epochs.
"""

import json

import numpy as np
import pytest

from scripts import mlwa_comment_studies as S
from scripts.run_matched_negative_control import smoothness
from scripts.run_reserved_calibration import band_difference, split_healthy, variance_shares
from src.data.matched_perturbation import BAND_EDGES_HZ, MatchedSmoothInjector
from src.data.physics_anomaly import BuckConverter, PhysicsAnomalyInjector
from src.data.preprocessor import StandardScaler

F = np.logspace(2, np.log10(50e3), 101)
W = 2 * np.pi * F
BANDS = np.digitize(F, BAND_EDGES_HZ[1:-1])


@pytest.fixture(scope="module")
def world():
    """Twenty healthy buck responses at different loads, standardized, and their scaler."""
    raw = []
    for load in np.linspace(0.5, 2.0, 20):
        conv = BuckConverter(include_parasitic_drop=True, rds_low=0.0).scaled(load=load)
        h = conv.transfer_function().frequency_response(W)
        raw.append(np.stack([h.real, h.imag], axis=-1))
    raw = np.array(raw)
    scaler = StandardScaler().fit(raw)
    return {"raw": raw, "scaler": scaler, "anchors": scaler.transform(raw)}


def _change_std(negative, anchor):
    """Change caused by the fault, in standardized units (the scaler is affine)."""
    return negative - anchor


def _band_energy(change):
    return np.array([np.sum(change[BANDS == k] ** 2) for k in range(len(BAND_EDGES_HZ) - 1)])


# ---------------------------------------------------------------- 1. matched injector
def test_matched_negatives_copy_size_and_band_energy_of_physical(world):
    scaler, anchors = world["scaler"], world["anchors"]
    conv = S.nominal_converter()
    matched = MatchedSmoothInjector(F, scaler, conv, seed=3)
    physical = PhysicsAnomalyInjector(F, scaler=scaler, converter=conv, seed=3)
    for x in anchors[:20]:
        neg_m, _, mode_m = matched.inject(x)
        neg_p, _, mode_p = physical.inject(x)
        assert mode_m == mode_p
        dm, dp = _change_std(neg_m, x), _change_std(neg_p, x)
        assert abs(np.linalg.norm(dm) / np.linalg.norm(dp) - 1) < 1e-2
        assert np.abs(_band_energy(dm) - _band_energy(dp)).sum() / _band_energy(dp).sum() < 1e-2
        assert np.abs(neg_m - neg_p).max() > 1e-3
        h1 = scaler.inverse_transform(neg_m[None])[0]
        h0 = scaler.inverse_transform(x[None])[0]
        smooth = smoothness(h1[:, 0] + 1j * h1[:, 1], h0[:, 0] + 1j * h0[:, 1], np.log10(F))
        assert np.isfinite(smooth) and smooth < 30
    assert matched.stats["unmatched"] == 0


def test_matched_injector_same_seed_same_output(world):
    scaler, anchors = world["scaler"], world["anchors"]
    a = MatchedSmoothInjector(F, scaler, S.nominal_converter(), seed=11)
    b = MatchedSmoothInjector(F, scaler, S.nominal_converter(), seed=11)
    for x in anchors[:3]:
        assert np.array_equal(a.inject(x)[0], b.inject(x)[0])


# ------------------------------------------------------------ 2. shared streams
@pytest.mark.parametrize("arm", ["heuristic", "physical", "matched"])
def test_injectors_leave_the_global_numpy_stream_alone(world, arm):
    np.random.seed(0)
    before = np.random.get_state()
    injector = S.make_injector(arm, 5, F, world["scaler"])
    for x in world["anchors"][:10]:
        injector.inject(x)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_heuristic_injectors_are_seeded_and_draw_fresh_values(world):
    x_all = world["anchors"][:5]
    a = S.make_injector("heuristic", 9, F, world["scaler"])
    b = S.make_injector("heuristic", 9, F, world["scaler"])
    outs_a = [a.inject(x)[0] for x in x_all]
    outs_b = [b.inject(x)[0] for x in x_all]
    for ya, yb in zip(outs_a, outs_b):
        assert np.array_equal(ya, yb)
    assert not np.array_equal(outs_a[0], outs_a[1])


# ------------------------------------------------------------------ 3. noise bank
def test_noise_bank_is_keyed_and_has_nominal_spread():
    raw = np.zeros((200, 101, 2))
    a = S.noisy(raw, S.MAIN_NOISE, 0, "train")
    assert np.array_equal(a, S.noisy(raw, S.MAIN_NOISE, 0, "train"))
    assert not np.array_equal(a, S.noisy(raw, S.MAIN_NOISE, 1, "train"))
    assert not np.array_equal(a, S.noisy(raw, S.MAIN_NOISE, 0, "val"))
    assert abs(a[..., 0].std() / 0.15 - 1) < 0.05  # magnitude, dB
    assert abs(a[..., 1].std() / 0.75 - 1) < 0.05  # phase, degrees


# ---------------------------------------------------------- 4. healthy split
def test_split_healthy_is_a_partition_independent_of_order():
    pool = np.arange(400) * 3 + 1
    parts = split_healthy(pool, 0)
    assert [len(parts[k]) for k in ("train", "stop", "calibration")] == [200, 100, 100]
    joined = np.concatenate([parts["train"], parts["stop"], parts["calibration"]])
    assert np.array_equal(np.sort(joined), np.sort(pool))
    shuffled = split_healthy(np.random.default_rng(0).permutation(pool), 0)
    for key in parts:
        assert np.array_equal(parts[key], shuffled[key])
    other = split_healthy(pool, 1)
    assert not np.array_equal(parts["train"], other["train"])


# --------------------------------------------------------- 5. rates and PPV
def test_rates_on_a_hand_computed_example():
    fault = np.array([True] * 10 + [False] * 10)
    healthy = ~fault
    modes = np.array(["Cout"] * 5 + ["Esr_C"] * 5 + ["none"] * 10)
    pred = np.zeros(20, bool)
    pred[:8] = True  # 8 of 10 faults flagged, all of the Cout ones and 3 Esr_C
    pred[10] = True  # 1 of 10 healthy flagged
    out = S.rates(pred, healthy, fault, modes)
    assert out["f1"] == pytest.approx(16 / 19)
    assert out["recall"] == pytest.approx(0.8)
    assert out["false_alarms_pct"] == pytest.approx(10.0)
    assert out["recall_Cout"] == pytest.approx(1.0)
    assert out["recall_Esr_C"] == pytest.approx(0.6)
    assert np.isnan(out["recall_Lout"])


def test_ppv_matches_bayes_formula():
    assert S.ppv(0.8, 0.08, 0.05) == pytest.approx(0.04 / (0.04 + 0.076))


# ------------------------------------------------------- 6. variance and bands
def test_variance_shares_follow_the_factor_that_varies():
    by_split = np.repeat(np.array([1.0, 2.0, 3.0, 4.0])[:, None], 5, axis=1)
    shares = variance_shares(by_split)
    assert shares["split"] > 0.999
    assert shares["seed"] < 1e-9
    by_seed = np.repeat(np.array([1.0, 2.0, 3.0, 4.0, 5.0])[None, :], 4, axis=0)
    shares = variance_shares(by_seed)
    assert shares["seed"] > 0.999
    assert shares["split"] < 1e-9


def test_band_difference_hand_example_interval_contains_point():
    flagged = np.array([0.1, 0.3, 0.0, 0.0])
    load = np.array([2.0, 3.0, 5.0, 6.0])
    out = band_difference(flagged, load)
    assert out["difference_pct"] == pytest.approx(20.0)
    assert out["n_low"] == 2 and out["n_high"] == 2
    assert out["ci_low_pct"] <= out["difference_pct"] <= out["ci_high_pct"]


# ------------------------------------------------------------- 7. training
def test_train_network_pairs_arms_and_reloads(world, tmp_path):
    anchors, scaler = world["anchors"], world["scaler"]
    train_x, stop_x = anchors[:16], anchors[16:20]
    out = {arm: tmp_path / arm for arm in ("physical", "matched")}
    models = {arm: S.train_network(arm, 7, train_x, stop_x, F, scaler, out[arm], epochs=2) for arm in out}
    prov = {arm: json.loads((out[arm] / "provenance.json").read_text()) for arm in out}
    assert prov["physical"]["initial_weights_sha256"] == prov["matched"]["initial_weights_sha256"]
    x = anchors[:8]
    loaded = S.load_network(out["matched"])
    np.testing.assert_allclose(S.embed(loaded, x), S.embed(models["matched"], x), atol=1e-5)
    prov_file = out["matched"] / "provenance.json"
    mtime = prov_file.stat().st_mtime_ns
    again = S.train_network("matched", 7, train_x, stop_x, F, scaler, out["matched"], epochs=2)
    assert prov_file.stat().st_mtime_ns == mtime
    np.testing.assert_allclose(S.embed(again, x), S.embed(loaded, x), atol=1e-5)
