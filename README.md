# ClimX daily weather emulator

Aurentium Technologies’ solution for the [ClimX challenge](https://ipl-uv.github.io/ClimX/) generates 256 possible daily weather sequences for the SSP2-4.5 climate scenario. We compute 15 annual climate indices for each sequence, then summarize the same ensemble two ways.

| Track | Output per grid cell and year | Kaggle submission | Public score |
| --- | --- | ---: | ---: |
| [Main](https://www.kaggle.com/competitions/climx-main-track) | Mean of each index | 59893971 | **0.10367** |
| [Uncertainty quantification](https://www.kaggle.com/competitions/climx-uq-track) | Nine quantiles of each index | 59894530 | **0.54169** |

These were our highest-scoring submissions on each track. The [submission record](checks/results.json) includes the SHA-256 checksums of the original forecasts.

## Try it without climate data

On Linux with Python 3.12, run these commands from the repository root. The tests use the [fitted schedules](weights/) and synthetic weather to check the calendar, five-day rainfall windows, donor pairing, and quantiles.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum --check SHA256SUMS
python test_model.py -v
```

**[Reproduce both forecasts](REPRODUCE.md)** with the five [organizer files](inputs.json). The guide covers data preparation, refitting, inference, validation, and daily NetCDF export. Budget about 133 GB for the inputs, 85 GiB for intermediate arrays, and 6 GiB for outputs. The repository excludes the original climate data and generated forecasts.

## How the model works

1. **Estimate warming.** We fit a global temperature response to CO₂, CH₄ and N₂O using three training scenarios, SSP1-2.6, SSP3-7.0 and SSP5-8.5. The [model](model.py) uses 2-, 12- and 50-year response times, nonnegative ridge regression and a smoothed residual shared across scenarios. SSP2-4.5 provides only forcings, dates and grid coordinates.
2. **Choose weather years.** Each ensemble member draws whole years from the 255 complete training years. We favor years close to the target in modeled warming and calendar time. The Gaussian widths are 0.45 K and 22 years for temperature, and 0.90 K and 36 years for precipitation. A deterministic sequence selects draws on a warming grid spaced at 0.30 K.
3. **Pair temperature and rainfall.** The [pairing algorithm](fit.py) matches temperature and rainfall from the same scenario and year where possible. This raises the share of matched draws from 2.65% to 67.85% while preserving every rainfall trajectory. We adjust daily temperatures using local seasonal responses and keep the sampled rainfall unchanged.
4. **Compute extremes.** We run the [official index functions](official/) on daily fields across the 192 × 288 grid. Percentile indices use the 1961–1990 historical reference. Five-day rainfall windows carry across December and January. The released calendar ends on December 30, 2100, so the final year has 364 days. Every realization has equal weight.

## What changed the scores

We broadened the range of years used for rainfall while keeping the temperature draws fixed. This improved Main by **0.00020** over our previous best. For UQ, correcting the calendar first raised the score from 0.54100 to 0.54149. Wider rainfall sampling added **0.00020**. The [comparison](checks/uq-comparison.json) found identical values for all 385,191,936 temperature quantiles across the two corrected UQ entries.

| Held-out scenario | Original Main | Wider rainfall Main | Change |
| --- | ---: | ---: | ---: |
| SSP1-2.6 | 0.010021 | 0.010795 | +0.000774 |
| SSP3-7.0 | 0.160382 | 0.162152 | +0.001770 |

These local comparisons use the full grid and all 86 years. We reused the holdouts during development, which limits what they tell us about other scenarios. At 92 sampled sites, the original narrower draws better preserved the relationship between wet days and temperature. Pairing recovered some of that relationship.

## Reproducibility

An [independent CPU replay](checks/replay.json) reproduced both fitted schedules byte for byte. Inference, assembly and validation took about 73 minutes with five workers on a 32 GiB machine, excluding input preparation and refitting.

Of 713,318,400 predictions, all rainfall statistics and day counts matched the submitted files exactly. Only 199 Main and 842 UQ temperature extrema differed, by at most 0.00006104 K. See the [per-index comparison](checks/forecast-comparison.json) and [reproduction notes](REPRODUCE.md#reproduction-results).

## License and attribution

Our code and fitted schedules use the [MIT license](LICENSE). The two index modules in [official/](official/) come from [IPL-UV/ClimX at 142de09](https://github.com/IPL-UV/ClimX/tree/142de0941414cf4b113dd44d2187b46aa53b5ae2/src) and retain their [original MIT license](official/LICENSE). The [ClimX data](https://huggingface.co/datasets/isp-uv-es/ClimX) has its own terms.
