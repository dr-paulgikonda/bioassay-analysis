"""Curves are fitted to data generated from known parameters."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import doseresponse as d


def make_curve(ic50=3e-7, hill=1.0, bottom=0.0, top=100.0, noise=2.0,
               lo=-9, hi=-4, n=10, seed=0):
    c = np.logspace(lo, hi, n)
    rng = np.random.default_rng(seed)
    y = d.four_pl(np.log10(c), bottom, top, np.log10(ic50), hill)
    return c, y + rng.normal(0, noise, n)


def test_recovers_a_known_ic50():
    c, y = make_curve(ic50=3e-7)
    fit = d.fit_4pl(c, y)
    assert abs(np.log10(fit.ic50) - np.log10(3e-7)) < 0.1
    assert fit.reliable


def test_confidence_interval_contains_the_true_value():
    c, y = make_curve(ic50=3e-7, seed=5)
    fit = d.fit_4pl(c, y)
    assert fit.ic50_ci[0] < 3e-7 < fit.ic50_ci[1]


def test_noisier_data_gives_a_wider_interval():
    widths = []
    for noise in (1.0, 5.0, 12.0):
        c, y = make_curve(noise=noise, seed=3)
        fit = d.fit_4pl(c, y)
        widths.append(np.log10(fit.ic50_ci[1] / fit.ic50_ci[0]))
    assert widths[0] < widths[1] < widths[2]


def test_ec90_is_nine_times_the_ic50_at_unit_hill_slope():
    c, y = make_curve(ic50=1e-6, hill=1.0, noise=0.5)
    fit = d.fit_4pl(c, y)
    assert abs(fit.ec(90) / fit.ic50 - 9.0) < 1.0


def test_a_curve_with_no_usable_transition_is_rejected():
    # True IC50 of 1 nM, but nothing is tested below 1 uM, so every well sits
    # on the upper plateau and the fit has no transition to anchor to.
    c = np.logspace(-6, -3, 8)
    y = d.four_pl(np.log10(c), 0.0, 100.0, np.log10(1e-9), 1.0)
    fit = d.fit_4pl(c, y + np.random.default_rng(0).normal(0, 1, 8))
    assert not fit.reliable
    assert fit.warnings


def test_an_ic50_extrapolated_past_the_top_dose_is_flagged():
    # The true IC50 sits a decade above the highest concentration tested.
    c = np.logspace(-9, -6, 8)
    y = d.four_pl(np.log10(c), 0.0, 100.0, np.log10(1e-5), 1.0)
    fit = d.fit_4pl(c, y + np.random.default_rng(0).normal(0, 1, 8))
    assert not fit.reliable


def test_a_curve_with_no_bottom_plateau_is_flagged():
    c = np.logspace(-9, -7, 6)              # only the top of the curve seen
    y = d.four_pl(np.log10(c), 0.0, 100.0, np.log10(3e-6), 1.0)
    fit = d.fit_4pl(c, y + np.random.default_rng(1).normal(0, 1, 6))
    assert not fit.reliable


def test_steep_hill_slope_raises_a_warning():
    c, y = make_curve(hill=4.0, noise=1.0, n=14)
    fit = d.fit_4pl(c, y)
    assert any("Hill" in w for w in fit.warnings)


def test_z_prime_grades_plates_correctly():
    rng = np.random.default_rng(2)
    good = d.z_prime(rng.normal(100, 3, 16), rng.normal(5, 3, 16))
    poor = d.z_prime(rng.normal(100, 25, 16), rng.normal(50, 25, 16))
    assert good > 0.5
    assert poor < 0.0


def test_percent_inhibition_anchors_on_the_controls():
    inh = d.percent_inhibition([5.0, 52.5, 100.0],
                               positive_control=[100.0], negative_control=[5.0])
    assert abs(inh[0] - 0.0) < 1e-9
    assert abs(inh[1] - 50.0) < 1e-6
    assert abs(inh[2] - 100.0) < 1e-9


def test_robust_scores_are_not_moved_by_one_extreme_value():
    base = list(np.random.default_rng(4).normal(0, 1, 40))
    without = d.robust_z_scores(base)
    with_outlier = d.robust_z_scores(base + [500.0])
    assert abs(without[0] - with_outlier[0]) < 0.2


def test_selectivity_index():
    assert abs(d.selectivity_index(cc50=5e-5, ic50=5e-7) - 100.0) < 1e-9


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
