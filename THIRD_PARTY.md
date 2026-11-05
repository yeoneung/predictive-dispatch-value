# Third party notices

The repository's MIT License covers the author's code, not upstream datasets.

## Measured loads

**Open Power System Data / CoSSMic.** Open Power System Data. 2020. Data Package Household Data. Version 2020-04-15. https://data.open-power-system-data.org/household_data/2020-04-15/. Primary measurements: CoSSMic; package contributor Adrian Minde, ISC Konstanz. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as specified in the [package metadata](https://data.open-power-system-data.org/household_data/2020-04-15/datapackage.json). Included arrays select two grid-import channels, difference cumulative readings at exact quarter-hour boundaries, filter eligible months and form chronological splits.

**UCI ElectricityLoadDiagrams20112014.** Trindade, A. (2015). ElectricityLoadDiagrams20112014 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58C86. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Included arrays select five meters using training-only eligibility, shift interval-end labels to interval starts, exclude two training clock-change dates and form the specified chronological splits.

## Historical electricity prices

Open Power System Data. 2018. Data Package Time series. Version 2018-06-30. https://doi.org/10.25832/time_series/2018-06-30. Primary data are attributed by the [source package](https://data.open-power-system-data.org/time_series/2018-06-30/). The extracted DE and DE-AT-LU series are aligned by UTC and converted from EUR/MWh to EUR/kWh. These data are not relicensed under the code's MIT License. Consult the source package and primary-provider terms for further reuse.

## Rainflow cycle counting

The vendored `research/deps/rainflow.py` is rainflow 3.2.0, copyright 2018 Piotr Janiszewski, MIT License. Its original notice is preserved in `research/deps/LICENSE.rainflow.txt`. The dependency can also be installed from https://pypi.org/project/rainflow/3.2.0/.
