"""
doseresponse.py - four-parameter logistic fitting, IC50 with a confidence
interval, and the plate statistics that decide whether a screen is believable.

An IC50 without a confidence interval is a number with no error bar presented
as a fact. Everything here returns the uncertainty alongside the estimate, and
`fit_4pl` refuses to report an IC50 the data cannot support.

Paul Gikonda
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def four_pl(x, bottom: float, top: float, log_ic50: float, hill: float):
    """Four-parameter logistic on a log10 concentration axis.

    y = bottom + (top - bottom) / (1 + 10^((log_ic50 - x) * hill))

    Fitting on log concentration rather than concentration is what makes the
    parameter errors meaningful: the curve is symmetric in log space, so the
    standard error of log_ic50 is interpretable and the confidence interval
    comes back asymmetric in concentration, which is correct.
    """
    return bottom + (top - bottom) / (1.0 + 10.0 ** ((log_ic50 - x) * hill))


@dataclass
class DoseResponse:
    """A fitted curve, its uncertainty, and whether it should be trusted."""

    bottom: float
    top: float
    log_ic50: float
    hill: float
    se: np.ndarray
    ic50: float
    ic50_ci: tuple[float, float]
    r2: float
    n: int
    span: float                  # concentration range covered, log10 units
    reliable: bool
    warnings: list[str]

    def predict(self, concentration) -> np.ndarray:
        return four_pl(np.log10(np.asarray(concentration, float)),
                       self.bottom, self.top, self.log_ic50, self.hill)

    def ec(self, percent: float) -> float:
        """Concentration giving `percent` of the fitted response span."""
        f = percent / 100.0
        return float(10 ** (self.log_ic50
                            + np.log10(f / (1.0 - f)) / self.hill))

    def report(self) -> str:
        lo, hi = self.ic50_ci
        lines = [
            f"IC50      {self.ic50:.4g}   95% CI {lo:.4g} to {hi:.4g}",
            f"Hill      {self.hill:.3f} +/- {self.se[3]:.3f}",
            f"top       {self.top:.3f} +/- {self.se[1]:.3f}",
            f"bottom    {self.bottom:.3f} +/- {self.se[0]:.3f}",
            f"R2        {self.r2:.4f}   n = {self.n}",
        ]
        for w in self.warnings:
            lines.append(f"WARNING   {w}")
        if not self.reliable:
            lines.append("The IC50 should not be quoted as a number from this "
                         "curve.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.report()


def fit_4pl(concentration, response, fix_bottom: float | None = None,
            fix_top: float | None = None) -> DoseResponse:
    """Fit a 4PL curve and judge whether the result is usable.

    Three failure modes are checked, because each produces a plausible-looking
    IC50 from data that does not contain one:

    1. The IC50 falls outside the concentration range tested. The curve is then
       extrapolating, and the value is an artefact of the model, not a
       measurement.
    2. The top or bottom plateau is not defined by the data, so the curve's
       asymptote is being invented.
    3. The Hill slope is far from unity, which usually means aggregation,
       a solubility limit, or a non-specific mechanism rather than a steep
       binding curve.
    """
    x = np.log10(np.asarray(concentration, float))
    y = np.asarray(response, float)

    lo, hi = float(np.min(y)), float(np.max(y))
    p0 = [lo, hi, float(np.median(x)), 1.0]
    bounds = ([-np.inf, -np.inf, x.min() - 3.0, 0.05],
              [np.inf, np.inf, x.max() + 3.0, 10.0])

    def model(xx, bottom, top, lic, hill):
        b = fix_bottom if fix_bottom is not None else bottom
        t = fix_top if fix_top is not None else top
        return four_pl(xx, b, t, lic, hill)

    popt, pcov = curve_fit(model, x, y, p0=p0, bounds=bounds, maxfev=20000)
    bottom, top, lic, hill = popt
    if fix_bottom is not None:
        bottom = fix_bottom
    if fix_top is not None:
        top = fix_top

    se = np.sqrt(np.diag(pcov))
    resid = y - model(x, *popt)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot else 0.0

    dof = max(1, len(y) - 4)
    t_crit = float(stats.t.ppf(0.975, dof))
    ci_log = (lic - t_crit * se[2], lic + t_crit * se[2])
    ic50 = float(10 ** lic)
    ic50_ci = (float(10 ** ci_log[0]), float(10 ** ci_log[1]))

    warnings: list[str] = []
    reliable = True

    if not (x.min() <= lic <= x.max()):
        warnings.append(
            f"IC50 lies outside the tested range "
            f"({10 ** x.min():.3g} to {10 ** x.max():.3g}); the curve is "
            "extrapolating")
        reliable = False

    span = float(x.max() - x.min())
    y_range = abs(top - bottom)
    top_defined = np.any(y > bottom + 0.9 * y_range)
    bottom_defined = np.any(y < bottom + 0.1 * y_range)
    if not (top_defined and bottom_defined):
        warnings.append("a plateau is not defined by the data; the asymptote "
                        "is being fitted, not measured")
        reliable = False

    if hill > 2.5 or hill < 0.4:
        warnings.append(
            f"Hill slope {hill:.2f} is far from unity; check for aggregation, "
            "a solubility limit or a non-specific mechanism")

    if ic50_ci[1] / max(ic50_ci[0], 1e-30) > 10.0:
        warnings.append("the 95% CI spans more than a tenfold range")
        reliable = False

    if r2 < 0.9:
        warnings.append(f"R2 of {r2:.3f} is low for a dose-response curve")

    return DoseResponse(bottom=float(bottom), top=float(top),
                        log_ic50=float(lic), hill=float(hill), se=se,
                        ic50=ic50, ic50_ci=ic50_ci, r2=r2, n=len(y),
                        span=span, reliable=reliable, warnings=warnings)


# ----------------------------------------------------------------------------
# Plate quality
# ----------------------------------------------------------------------------

def z_prime(positive, negative) -> float:
    """Z' = 1 - 3(sd_p + sd_n) / |mean_p - mean_n|  (Zhang, Chung & Oldenburg).

    Above 0.5 the assay is excellent, 0 to 0.5 is marginal and usable only for
    large effects, below 0 means the controls overlap and the plate carries no
    information.
    """
    p = np.asarray(positive, float)
    n = np.asarray(negative, float)
    sep = abs(p.mean() - n.mean())
    if sep == 0:
        return float("-inf")
    return float(1.0 - 3.0 * (p.std(ddof=1) + n.std(ddof=1)) / sep)


def z_factor(sample, positive, negative) -> float:
    """Z computed from the sample population rather than the controls."""
    s = np.asarray(sample, float)
    p = np.asarray(positive, float)
    n = np.asarray(negative, float)
    sep = abs(p.mean() - n.mean())
    return float(1.0 - 3.0 * (s.std(ddof=1) + n.std(ddof=1)) / sep)


def signal_window(positive, negative) -> float:
    """Signal window: (|mean_p - mean_n| - 3(sd_p + sd_n)) / sd_p."""
    p = np.asarray(positive, float)
    n = np.asarray(negative, float)
    return float((abs(p.mean() - n.mean())
                  - 3.0 * (p.std(ddof=1) + n.std(ddof=1))) / p.std(ddof=1))


def percent_inhibition(signal, positive_control, negative_control):
    """Normalise raw signal to percent inhibition between the two controls."""
    p = float(np.mean(positive_control))
    n = float(np.mean(negative_control))
    return 100.0 * (np.asarray(signal, float) - n) / (p - n)


def robust_z_scores(values) -> np.ndarray:
    """Median and MAD based scores, for hit picking on a plate with outliers."""
    v = np.asarray(values, float)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    if mad == 0:
        return np.zeros_like(v)
    return (v - med) / mad


def hit_threshold(values, n_mad: float = 3.0) -> float:
    """Hit cut-off at `n_mad` robust standard deviations from the median."""
    v = np.asarray(values, float)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return med + n_mad * mad


# ----------------------------------------------------------------------------
# Selectivity
# ----------------------------------------------------------------------------

def selectivity_index(cc50: float, ic50: float) -> float:
    """SI = CC50 / IC50. Below about 10, activity and toxicity overlap."""
    return cc50 / ic50


def combination_index(ic50_a: float, ic50_b: float,
                      dose_a: float, dose_b: float) -> float:
    """Chou-Talalay combination index at one fixed-ratio point.

    CI < 1 synergy, CI = 1 additivity, CI > 1 antagonism.
    """
    return dose_a / ic50_a + dose_b / ic50_b
