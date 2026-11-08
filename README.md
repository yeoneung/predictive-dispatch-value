# Predictive battery dispatch under electricity tariffs

Experimental code and numerical results for **When predictive battery dispatch adds value: tariffs, prices and rule calibration**.

The study separates the opportunity beyond a calibrated rule from the savings achieved by an implementable controller. It compares deterministic and stochastic dynamic programming, rolling-horizon linear programming, tariff-aware rules, and perfect-information bounds on seven measured load series covering 44 site-months.

## Main results

Savings below are rule cost minus controller cost, in EUR per site-month. Positive values favor the controller. Price comparisons use commands selected before current-load observation and the same nonexport safety limiter.

| Price and tariff | Point DP | LP-MPC | Stochastic DP |
| --- | ---: | ---: | ---: |
| TOU spread 0.20 EUR/kWh with linear excess charge | -110.57 | -325.20 | 127.30 |
| TOU spread 0.30 EUR/kWh with linear excess charge | -75.43 | -261.67 | 183.61 |
| Historical German prices with linear excess charge | -85.07 | -88.24 | -39.16 |

The high-spread stochastic savings are positive at all seven sites. Their paired 95% intervals are [108.98, 146.02] and [163.64, 204.30]. The TOU schedules are controlled counterfactuals, not the customers' actual contracts. Under pure TOU arbitrage the calibrated rule already attains the perfect-information LP cost to numerical tolerance.

Monthly-maximum cases use observed-current-load recourse. At the reference rate, stochastic DP improves on point DP by 367.14 EUR/month but saves -64.34 EUR/month relative to the rule, with interval [-142.82, 15.17]. Three of seven sites benefit. At the training-matched rate, savings over the rule are -20.63 EUR/month, with interval [-37.30, -4.19]. These results distinguish useful uncertainty modeling from aggregate superiority over a strong rule.

## Install and verify

Python 3.11 is the tested interpreter. From the repository root:

```sh
python -m pip install -r requirements.txt
python research/verify_release.py
python -m unittest discover -s research -p "test_*.py" -q
python research/analyze.py --require-complete
python research/analyze_extensions.py --complete
python research/analyze_preinterval.py --complete
python research/analyze_comparator_completion.py --strict
```

These commands audit the stored results; they do not repeat the full experiments. The 34 unit tests include 600 independent LP checks of the constant-price performance bound, as well as checks of the Bellman value bounds, restricted-action equivalence, prefix discharge dominance and terminal-inventory tightness. The extension audit checks 1,065 trajectories, the pre-interval audit checks 240 trajectories, and the comparator audit checks 60 additional trajectories. The audits recompute physical constraints, billing, inventory credit and the applicable information restrictions.

The numerical kernels run on CPU with Numba. Monthly state-parallel execution uses six threads per worker. Two workers are the default; reduce this on a smaller machine. There is no CUDA dependency or neural-network training.

## Repository contents

| Directory | Contents |
| --- | --- |
| `research/` | Controllers, LP/MILP oracles, experiment runners, audits and unit tests |
| `data/` | Frozen load splits, selected price arrays, input hashes and source attribution |
| `results/` | Interval-tariff cases and their controller trajectories |
| `monthly_anchor/` | Monthly rules and full-sequence perfect-information bounds |
| `extensions/` | Battery-size, price, monthly-state and pre-interval comparisons |
| `analysis/` | Machine-readable site/month results, paired intervals and audit reports |

`analysis/comparator_completion/report.json` contains the principal three-controller comparisons. `analysis/extensions/report.json` covers size and observed-load extensions. `analysis/preinterval/report.json` covers command timing, grid refinement and uncertainty-aware rules. Repeated tariff and size settings reuse the same measured sites; they are not independent datasets.

## Reproduce experiments

Run the following from the repository root. Completed cases are preserved and skipped. To repeat an experiment from scratch, use a separate working copy with the relevant output directory empty; do not run two writers for the same case.

```sh
python research/pipeline.py --group opsd
python research/pipeline.py --group uci
python research/oracle.py --seconds 60
python research/rule_robustness.py --all-cases
python research/pooled_forecast.py
python research/monthly_anchor.py
python research/size_extension.py --workers 2 --kinds 2,3
python research/size_extension.py --workers 2 --kinds 0,1
python research/monthly_control_extension.py --workers 2
python research/monthly_lp_extension.py --workers 2
python research/monthly_control_extension.py --workers 2 --ns 33 --nm 81 --first-month --methods corrected_dp
python research/price_extension.py --workers 2 --regimes tou,dayahead
python research/price_rule_extension.py --workers 2
python research/price_extension.py --workers 2 --grid 81 --spreads 0.2,0.3 --tariffs hinge --regimes tou,dayahead
python research/preinterval_extension.py --workers 2
python research/preinterval_extension.py --workers 2 --grid 81
python research/preinterval_rule_check.py --workers 2
python research/price_lp_extension.py --workers 2
python research/monthly_parallel_extension.py --workers 2
python research/price_nominal_audit.py
```

The serial monthly reference runner is `monthly_stochastic_extension.py`. The state-parallel implementation preserves per-cell arithmetic order. The stored five-month comparison has identical actions, SOC and grid exchange; it is not a controlled speed benchmark. Repeating `monthly_parallel_audit.py` requires the retained serial `industrial3_reference` output, which is included.

Price LP-MPC and point/stochastic DP share the current-local-day horizon, terminal credit and 16-step corrected forecast prefix. Monthly LP-MPC uses a 24-hour horizon and a different forecast tail; monthly point versus stochastic DP is the matched uncertainty ablation.

## Data and interpretation

Input paths are repository-relative. `data/manifest.json` records input SHA-256 hashes, training-only meter selection, battery dimensions and tariff calibration. All frozen load arrays are included; the full upstream archives are not needed for auditing or running the experiments. See [data sources and preparation](data/README.md) for attribution and raw-source reconstruction.

SOC is continuous across days and months; only the billing peak resets. Costs include purchased energy, tariff charges, linear AC throughput cost and a separately recorded terminal-inventory credit. Cycle-depth sensitivities revalue complete trajectories without re-optimizing them. Confidence intervals use 4,000 paired two-month circular-block replicates within each observed site, not a population sample of unseen sites.

The constant-price bound assumes linear excess charging, the stated terminal credit and contemporaneous load observation. Exact action search refers to the represented interpolated continuation, not an exact continuous-state value function. Full-sequence LP values and timed MILP bounds are retained separately from feasible incumbents.

## License and contact

Original code is available under the [MIT License](LICENSE). Data and the vendored `rainflow` module retain their own licenses and attributions; see [third-party notices](THIRD_PARTY.md).

Yeoneung Kim, Department of Industrial Engineering, Yonsei University. Contact: yeoneung@yonsei.ac.kr.
