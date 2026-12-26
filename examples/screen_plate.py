"""
A primary screen followed by dose-response confirmation, worked end to end.

Plate data are simulated with a known hit rate and known IC50 values so that
the quality statistics and the recovered potencies can be checked against the
truth. Replace the plate matrix with a reader export and nothing else changes.

    python examples/screen_plate.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import doseresponse as d

rng = np.random.default_rng(17)


def main() -> None:
    # ---- Primary screen: one 96-well plate, 80 compounds, 8 controls each ---
    neg = rng.normal(5.0, 2.5, 8)        # vehicle, no inhibition
    pos = rng.normal(100.0, 4.0, 8)      # full inhibition control

    n_cmpd = 80
    active = rng.random(n_cmpd) < 0.06   # a 6% true hit rate
    signal = np.where(active,
                      rng.normal(78.0, 12.0, n_cmpd),
                      rng.normal(6.0, 5.0, n_cmpd))

    print("PLATE QUALITY")
    zp = d.z_prime(pos, neg)
    grade = ("excellent" if zp > 0.5 else
             "marginal, large effects only" if zp > 0 else "unusable")
    print(f"  Z'            {zp:6.3f}   {grade}")
    print(f"  signal window {d.signal_window(pos, neg):6.2f}")
    print(f"  control sep.  {pos.mean() - neg.mean():6.1f} units")

    if zp <= 0:
        print("\n  Controls overlap. This plate carries no information; "
              "stop here.")
        return

    inhibition = d.percent_inhibition(signal, pos, neg)
    cut = d.hit_threshold(inhibition, n_mad=3.0)
    hits = np.where(inhibition > cut)[0]

    print(f"\nHIT PICKING")
    print(f"  robust cut-off (median + 3 MAD): {cut:.1f}% inhibition")
    print(f"  {len(hits)} hits from {n_cmpd} compounds "
          f"({100 * len(hits) / n_cmpd:.1f}%)")
    print(f"  true actives placed on the plate: {int(active.sum())}")
    found = sum(1 for h in hits if active[h])
    print(f"  recovered {found} of {int(active.sum())}, "
          f"{len(hits) - found} false positives")

    # ---- Confirmation: full dose-response on three of the hits -------------
    print("\nCONFIRMATION")
    truth = {"MKU-0412": 2.4e-7, "MKU-0637": 8.1e-6, "MKU-0809": 4.5e-8}
    conc = np.logspace(-9, -4, 10)
    for name, true_ic50 in truth.items():
        y = d.four_pl(np.log10(conc), 2.0, 98.0, np.log10(true_ic50), 1.05)
        y = y + rng.normal(0, 3.5, len(conc))
        fit = d.fit_4pl(conc, y)
        lo, hi = fit.ic50_ci
        print(f"\n  {name}   (true IC50 {true_ic50:.3g} M)")
        print(f"    IC50 {fit.ic50:.3g} M   95% CI {lo:.3g} to {hi:.3g}")
        print(f"    Hill {fit.hill:.2f}   R2 {fit.r2:.4f}")
        covered = "yes" if lo <= true_ic50 <= hi else "NO"
        print(f"    interval covers the true value: {covered}")
        for w in fit.warnings:
            print(f"    warning: {w}")

        cc50 = true_ic50 * rng.uniform(20, 400)
        si = d.selectivity_index(cc50, fit.ic50)
        verdict = "progress" if si >= 10 else "cytotoxicity overlaps activity"
        print(f"    CC50 {cc50:.3g} M, selectivity index {si:.0f}  ->  {verdict}")


if __name__ == "__main__":
    main()
