# bioassay-analysis

Four-parameter logistic fitting, IC50 with a confidence interval, and the
plate statistics that decide whether a screen is worth believing.

An IC50 without a confidence interval is a number with no error bar presented
as a fact. Every estimate here comes back with its uncertainty, and `fit_4pl`
refuses to certify an IC50 the data cannot support.

## Install

```
git clone https://github.com/dr-paulgikonda/bioassay-analysis
cd bioassay-analysis
pip install numpy scipy
```

## Use

```python
import doseresponse as d

fit = d.fit_4pl(concentration, percent_inhibition)
print(fit)                 # IC50, CI, Hill, plateaus, R2, warnings
fit.ec(90)                 # EC90 from the fitted curve
fit.reliable               # False when the curve should not be quoted
```

Run the worked example:

```
python examples/screen_plate.py
```

A 96-well primary screen — Z′, signal window, robust hit picking — followed by
dose-response confirmation of three hits against their known true IC50 values.
One of the three confidence intervals misses the truth, which is what a 95%
interval is supposed to do about one time in twenty.

## Why fitting is done on log concentration

The 4PL is symmetric in log space and skewed in linear space. Fitting on
log₁₀(concentration) makes the standard error of the IC50 parameter
interpretable, and returns a confidence interval that is **asymmetric in
concentration** — wider on the high side — which is the correct shape.

## The three ways a plausible IC50 can be wrong

`fit_4pl` checks each one and sets `reliable = False`:

1. **The IC50 falls outside the tested range.** The curve is extrapolating.
   The number is a property of the model, not a measurement.
2. **A plateau is not defined by the data.** If no well reaches the top or the
   bottom, the asymptote is being invented by the optimiser, and the IC50 is
   anchored to it.
3. **The interval spans more than tenfold.** The potency is then known to
   within an order of magnitude, which is not a result.

A Hill slope far from unity raises a separate warning. Steep slopes usually
mean aggregation, a solubility limit, or a non-specific mechanism — not a
steep binding curve.

## Plate quality

| Function | What it says |
|---|---|
| `z_prime(pos, neg)` | > 0.5 excellent, 0–0.5 large effects only, < 0 controls overlap and the plate carries no information |
| `z_factor(sample, pos, neg)` | the same, computed from the sample population |
| `signal_window(pos, neg)` | control separation in units of control spread |
| `percent_inhibition(...)` | normalises raw signal between the two controls |
| `robust_z_scores(...)` | median/MAD scores, so one blown well does not move the cut-off |
| `hit_threshold(..., n_mad=3)` | hit cut-off that survives outliers |

Mean and SD are deliberately not used for hit picking. One saturated well
shifts a mean-based threshold enough to hide real actives; the MAD does not
move.

## Selectivity

```python
d.selectivity_index(cc50, ic50)          # below ~10, toxicity overlaps activity
d.combination_index(ic50_a, ic50_b, dose_a, dose_b)   # Chou-Talalay
```

## Tests

```
python tests/test_doseresponse.py
```

Twelve tests against curves built from known parameters: the IC50 is recovered,
the interval covers the true value, the interval widens with noise, EC90 is
nine times the IC50 at unit Hill slope, and each of the three unreliable-curve
cases is caught.

## Scope

Curve fitting and plate statistics. Not a LIMS, not a plate reader driver, and
no normalisation for plate position effects — row and column artefacts need a
spatial model and a decision about whether to correct or to re-run, which is a
judgement, not a default.

## Licence

MIT.
