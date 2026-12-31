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


# ------------------------------------------------- 9. noisy values shown in the paper
def test_paper_uses_repeated_noise_and_keeps_archived_clean_values(tmp_path, monkeypatch):
    from scripts import generate_mlwa_submission_artifacts as G

    names = ("zero_p975_f1", "auc_pr_pi05", "zero_p975_recall", "fp_p975", "fpr_p975")
    net = {n: {"mean": 0.1, "sample_std": 0.2} for n in names}
    other = {n: 0.1 for n in names}
    levels = [{"sigma_db": 0.0, "sigma_deg": 0.0, "key": "clean"}, {"sigma_db": 0.15, "sigma_deg": 0.75, "key": "n"}]
    both = {"carla_transformer_ssa": {"clean": net, "n": net}, "pca_var99": {"clean": other, "n": other},
            "pca_d10_retro": {"clean": other, "n": other}}
    new = {m: {"mean": v} for m, v in (("f1", 0.9), ("ap05", 0.8), ("recall", 0.7), ("false_alarms_pct", 6.0))}
    repeated = {"0.15": {"transformer": new, "pca_var99": new}}
    seeds = {"0.15": {m: {"sd_over_seeds": 0.05} for m in ("f1", "ap05", "false_alarms_pct")}}
    files = {
        "fra_noise_frozen_vs_recalibrated.json": {
            "noise_levels": levels, "frozen": both, "recalibrated": both,
            "noisy_refit_recalibrated": {"pca_d8_noisyrefit": {"clean": other, "n": other}}},
        "repeated_noise.json": {"summary": {"benchmark": {"frozen": repeated, "recalibrated": repeated}}},
        "repeated_noise_additions.json": {
            "pca_d8_refit": {"0.15": {**new, "f1": {"mean": 0.6}}},
            "network_by_seed": {"benchmark": {"frozen": seeds, "recalibrated": seeds}}},
    }
    for name, payload in files.items():
        (tmp_path / name).write_text(json.dumps(payload))
    monkeypatch.setattr(G, "RESULTS_DIR", tmp_path)
    ns = G._load_noise_study()
    cell = ns["frozen"]["carla_transformer_ssa"]
    assert cell["clean"]["zero_p975_f1"]["mean"] == 0.1
    assert cell["n"]["zero_p975_f1"] == {"mean": 0.9, "sample_std": 0.05}
    assert cell["n"]["fpr_p975"]["mean"] == pytest.approx(0.06)
    assert ns["recalibrated"]["pca_var99"]["n"]["fp_p975"] == 6.0
    assert ns["noisy_refit_recalibrated"]["pca_d8_noisyrefit"]["n"]["zero_p975_f1"] == 0.6
    assert "pca_d10_retro" not in ns["frozen"]


def test_guard_band_recall_uses_each_realization_threshold(tmp_path):
    from scripts.summarize_repeated_noise_additions import guard_band
    from scripts.run_reserved_calibration import COMPARATORS

    level = S.NOISE_LEVELS.index(S.MAIN_NOISE)
    d = {"cohort_stratum": np.array(["intermediate_single"] * 5 + ["healthy_inrange"]),
         "cohort_fault": np.array([*S.FAULTS, "none"])}
    val = np.stack([np.full(10, 1.0), np.full(10, 3.0)])
    cohort = np.tile(np.array([0.0, 2.0, 2.0, 4.0, 4.0, 9.0]), (2, 1))
    (tmp_path / "noise").mkdir()
    keep = {"clean/val": np.full(10, 1.0), f"{level}/frozen/val": val, f"{level}/frozen/cohort": cohort}
    for m in COMPARATORS:
        np.savez(tmp_path / "noise" / f"{m}_0.npz", **keep)
    for s in S.SEEDS_10:
        np.savez(tmp_path / "noise" / f"transformer_{s}.npz", **keep,
                 **{f"{level}/recal/val": val, f"{level}/recal/cohort": cohort})
    out = guard_band(d, tmp_path)
    assert out["frozen"]["raw_knn5"]["all"]["mean"] == pytest.approx(0.8)
    assert out["recalibrated"]["transformer"]["all"]["mean"] == pytest.approx((0.8 + 0.4) / 2)
    assert out["recalibrated"]["raw_knn5"]["Esr_C"]["mean"] == pytest.approx(0.5)
