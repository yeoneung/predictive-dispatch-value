# Predictive battery dispatch under tariff and load uncertainty

Replication materials for "When does predictive battery dispatch pay for itself? The roles of tariff timing, load uncertainty and rule calibration", Yeoneung Kim, Yonsei University.

The study compares predictive dispatch with calibrated rules on 91 measured load profiles covering 450 meter-months. Battery operation, tariffs and service fees are simulated. The repository contains the processed inputs, experiment code and reference results for the main paper and the numerical supplement.

| To inspect | Start here |
| --- | --- |
| Data providers, terms and transformations | [Input sources](data/SOURCES.md) |
| Experiment settings and controllers | [Design](experiments/design.py) and [dispatch](experiments/engine.py) |
| Meter and tariff comparisons | [Analysis tables](analysis/) and [case records](results/) |
| Supplement and service fees | [Numerical supplement](supplementary/Supplementary_material.pdf) and [offline fee calculator](supplementary/Fee_explorer.html) |

## Run locally

Use 64-bit CPython 3.11. The pinned environment in requirements.txt was tested under Windows. The processed arrays are included. The original provider archives are available from the sources listed above. No network or legacy research folders are used after Python dependencies are installed. A LaTeX installation is unnecessary for numerical replication. Run from this folder.

    python -m pip install -r requirements.txt
    python reproduce.py smoke
    python reproduce.py check
    python reproduce.py full --workers 3 --dest rerun

Smoke checks monthly costs for the warehouse 0.20 spread, a serial-error case, a monthly rollout and three tariffs at one industrial plant. Check verifies the 91 input checksums, tests the optimizer against independent linear programs, checks advance commands and monthly interpolation, recomputes the analytical and sensitivity tables from stored case records, checks 520 trajectories and compares every output CSV against the reference. Full runs all controllers first, then repeats the checks. Computation may take tens of minutes or longer, especially for monthly grid refinement. Start with one worker on low-memory systems. Use a fresh destination for independent repetition. Completed JSONs under that destination act as restart markers. Delete no reference results. Do not run with Python optimization flags because the integrity checks use assertions.

To rebuild article graphics and editable table rows using the reference outputs use

    python experiments/exhibits.py --out regenerated

For a fresh full run, also specify --analysis rerun/analysis --input rerun/results. The four vector figures and all numerical row files are regenerated from cost records. Table 3 reports medians of the meter-level scores in forecast.csv and direct_metrics.csv.

## Navigation

- data/SOURCES.md documents provider terms, transformations, units and the simulated contract components. data/panel.json gives selection sets and digests.
- experiments/design.py defines splits, prices, residual states and the basic rule grid. engine.py implements physical dispatch, advance commands and marginal cost merging. run.py applies these routines to 712 combinations of meter, tariff and sensitivity, with independent accounting on every output.
- forecast.py implements the common direct predictor, rolling lookahead and expanded rules. robust.py generates the seven-meter lag/direct checks and the Markov screen. stress.py applies the expanded library, decision.py produces direct-forecast validation and paired German minute checks, slope.py checks uniform and zero penalties, and certainty.py uses the means of the direct planner's distributions. These runs add comparisons to the core design. The initial protocol is descriptive, not a preregistration. The expansion of price percentiles and the direct forecast checks followed the first comparison. Each test record remains outside coefficient fitting and rule selection.
- diagnose.py handles rolling historical blocks and calibration. checks.py, certificate.py and audit.py perform independent numerical and accounting checks. The cycle counter in experiments/vendor retains its MIT license.
- The compressed trajectory columns are commanded kW, delivered kW, closing deliverable inventory in kWh above minimum and grid import in kW. Monthly records include the change in inventory value, so they telescope to sequence costs. Only development and selected device cases retain full trajectories. All other trajectories can be regenerated.
- analysis/replay.csv and contrasts.csv use the basic rule. comparisons.csv explicitly identifies each reference. The strong reference expands both the forecasting choices and the price percentiles. Use panel extra, method ridge8 and reference strong for the distributional column in Table 1. certainty.csv contains its point counterpart. low_slope.csv uses a common 0.15 EUR/kWh slope or zero for da2022_only. Never add rows across alternative tariffs as if they were distinct customers.
- analysis/fee_policy.csv is the direct-planner service screen, while gate.csv is an exploratory Markov screen. device.csv, grid_months.csv, rainflow.csv and certificate.csv record the physical, numerical and theoretical checks. The modelrun measure is the stationary ratio of occupancy to starts. Observed censored runs are retained.

## Interpretation

All tariffs are replay scenarios on historical grid imports. No measured deployment, population sampling or guarantee of economic return is implied. The German day-ahead price arrays for 2022 and 2024 are transferred onto earlier loads. The Irish component is an energy rate schedule. The matched excess charge is separate and synthetic. Calendar-block intervals are conditional on the selected meters and histories. The thresholds for service fees are illustrations.

See [data sources](data/SOURCES.md) for attribution and terms of reuse. The data providers, [rainflow](experiments/vendor/rainflow_LICENSE.txt) and [Elsevier document class](supplementary/elsarticle.cls) retain their respective terms. The repository license applies to the author's software.

## Follow-up experiments

This edition includes 49 unique industrial profiles from a separate source in addition to the original 42. Checks cover 91 inputs, 450 meter-months and 1,317,500 evaluation quarters. The audit.json counts describe the original design only. Run all commands from the repository root or the extracted replication directory. The full and check entry points include the follow-up analyses. A smoke run additionally tests one direct serial case, one monthly direct rollout and all three industrial pricing conditions at a single plant.

For the follow-up alone, use a fresh output directory. Each job checks the physical balances and costs against its command trajectory before saving monthly records. The scripts skip completed cells in the chosen output directory. For a clean rerun use a new destination whenever model settings change.

    python experiments/direct_tests.py --workers 4 --out extension_run
    python experiments/monthly_direct.py --workers 4 --out extension_run
    python experiments/industry.py --workers 4 --out extension_run
    python experiments/industry_screen.py --workers 4 --out extension_run
    python experiments/extension_checks.py
    python experiments/report.py --input results --out extension_analysis
    python experiments/extension_report.py --input extension_run --out extension_analysis

The last two commands use the archived initial cost records for comparison with the fresh extension. To regenerate both sets of records from scratch use reproduce.py full. The independent data preparation script and source transformations are documented in data/SOURCES.md.

- direct_dp.py and direct_tests.py implement the direct solver, residual transition model, opening continuation and battery sensitivities. The 1,368 daily runs comprise 114 site and price pairs with 12 settings. The 35 additional meters use the two transferred price paths. Seven development meters use six schedules, and the two German meters also use the historical schedule. The 16-node check changes only the direct prefix. All settings recalibrate the rule. The paired comparison uses the same accelerated solver for its base and alternatives. Candidate traversal and grouped interpolation can change numerical ties relative to the original implementation. Original and paired results are both retained.
- monthly_direct.py uses 24 intact training error rows per origin and controls with shuffled columns and mean errors. Seeds depend only on the fixed position in the 42-meter list. The generator permutes each lead independently, preserving its complete sample. The 16-quarter horizon stops at month end and the measured terminal inventory carries over.
- industry.py runs the external hypotheses and industry_screen.py evaluates validation performance of the selected rules with the same illustrative 50 EUR fee. All 147 evaluation records and 147 validation records are in results/extension alongside the 42 monthly records and 1,368 daily sensitivity records.
- extension_checks.py verifies the new Bellman computation by enumeration at 800 states and checks both new planners by perturbing current and future load. extension_report.py rebuilds analysis/extension_months.csv (9,726 rows), extension_summary.csv, direct_paired.csv, direct_deltas.csv, serial_scores.csv and industry_screen.csv. Positive gain means lower cost than the paired rule. Calendar intervals draw common months jointly within each source-year and meter intervals resample entire profiles. Cohorts from different industrial years contain different customers. The serial run diagnostic measures the remaining length of an exceedance at a positive forecast origin, capped at the specified number of quarters. It differs from the run-start diagnostic of the calendar model.
- Rebuilding exhibits also writes effect.tex, industrial.tex, cohorts.tex, serial.tex, sensitivity.tex and physics.tex. Table 1B reports two-month block and whole-meter intervals in separate columns. Table 2A uses the industrial index rows. Table 2B averages nameplate capacity and exposure-matched rates across plants within each year and reads whole-plant intervals from extension_summary.csv. The 2017 contribution is the sum of matched gains on that cohort divided by the sum across both cohorts. Both cohorts have four months per plant. Table C.1 uses the direct paired sensitivity design. The historical device results in feedback.tex are retained as supporting numerical rows for Section 4.3.


## Supplementary material and interactive fee calculations

The numerical companion is in supplementary/Supplementary_material.pdf. Sections S1–S7 cover the sample, predictive calibration, individual economic outcomes, battery sensitivity, monthly peaks, industrial profiles and numerical checks. The paper retains its proof, replication details and sensitivity analyses in Appendices A–C. The companion provides a detailed record of the underlying calculations.

Open supplementary/Fee_explorer.html locally in a browser with JavaScript enabled. No network access is required. Choose a panel and a tariff and vary the hypothetical monthly service fee from 0 to 200 EUR. Export the displayed scenario as CSV. The eligible populations are the 35 additional Portuguese meters and the 49 German industrial profiles used in the fee analysis. The results use fixed dispatch trajectories. Repricing the fee does not rerun the controller.

Rebuild the companion from the included arrays and analysis tables with the pinned packages installed.

    python supplementary/build.py --out companion

The builder reads the archived numbers, checks gains, cost components, sample sizes and screening outcomes and writes supplement.tex, the same elsarticle.cls as the main paper, six vector plots and the offline HTML. For the printable report, change to the companion folder and run pdflatex supplement.tex twice. The source requires a standard LaTeX installation including Latin Modern, amsmath, amssymb, amsthm, booktabs, microtype, geometry, graphicx, placeins, xurl and hyperref. The scripts for numerical replication and the HTML viewer work without a TeX installation.

