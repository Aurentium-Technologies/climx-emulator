# Reproducing the ClimX forecasts

Follow these steps from the repository root. The default run produces both of [our best entries](README.md). The calendar-only comparison and daily weather export are optional.

## 1. Set up the environment

Use Python 3.12 on Linux. We tested with Python 3.12.3, an Intel Core i7-10810U with 6 cores and 12 hardware threads, and 32 GiB of RAM. The computation uses CPU implementations of NumPy, xarray and xclim. It needs no accelerator or Kaggle credentials. Use fewer workers on a smaller machine.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
sha256sum --check SHA256SUMS
python test_model.py -v
```

The tests use the bundled weights and synthetic weather. Continue below for a full run.

Pip may warn about [netCDF4 1.7.1](https://pypi.org/project/netCDF4/1.7.1/). The maintainers withdrew that release because remote OPeNDAP access was broken. We pin the version used for the submitted model and read the downloaded NetCDF files from local disk.

## 2. Prepare the inputs

```bash
export CLIMX_DATA="$PWD/climx-data/full"
export CLIMX_STAGE="$PWD/work/stage"
```

Obtain the five original NetCDF files named in [inputs.json](inputs.json) from the [pinned organizer release](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/262ab0501be8808e909e768e489926356f6639e8/full). Place them directly under `CLIMX_DATA`, or point this variable at the full release. The data is excluded from this package. Allow approximately 133 GB for the required archives, 85 GiB for the daily strips and 6 GiB for inference outputs. The full daily export of one realization requires additional disk space.

First stage the original daily inputs. The stage command verifies the source hashes, converts the daily fields to latitude strips and records checksums. It requires a new stage directory. If an existing stage was built from this release, use `python inputs.py check` to check the dimensions and dates or `python inputs.py hash --report work/stage-sha256.json` to recompute the hashes.

```bash
mkdir -p work
python inputs.py stage --workers 3 --report work/stage-sha256.json
diff -u checks/stage-sha256.json work/stage-sha256.json
```

For a separate input check, compare the first and last daily map from every staged year with the released NetCDF files. This also checks each source grid against the test forcing grid and checks that the last day used in 2100 is the final day in the source file.

```bash
python stage_check.py --report work/source-boundaries.json
```

## 3. Refit the model (optional)

Skip to [inference](#4-generate-both-forecasts) to use the bundled weights. Otherwise, refit all parameters and compare the plans to the supplied schedules. Add `--fresh` to train without reading the supplied parameters. The training procedure uses only the provided data. The location-specific response slopes are derived deterministically from the staged training fields when each strip is loaded.

```bash
python fit.py --output work/refit
```

## 4. Generate both forecasts

Run inference directly from the supplied plans. For the independently refitted version use `--weights work/refit`. Each output directory must be new to avoid mixing runs.

```bash
python predict.py --weights weights --workers 5 --output work/strips
python assemble.py --strips work/strips --output work/forecast
python verify.py work/forecast
```

The files are `work/forecast/climx-main.parquet` and `work/forecast/climx-uq.parquet`. The validation report covers the full readback, calendar limits, row and column order, monotonicity, and consistency with means of 256 members. Byte digests include the Parquet encoder and can depend on library versions. Use `--expected expected.json` with the exact original upload pair. The independent replay has a [separate validation record](checks/replay-validation.json). A small number of temperature extrema can differ at float32 precision. See [reproduction results](#reproduction-results) below.

## Optional checks

### Compare rainfall settings

For the UQ control, use the original aligned schedule to calculate both temperature and precipitation from daily inputs. This also corrects the short final year. Omit `--refit` to use the saved original parameters. The calendar run needs a separate output directory and about 5 GiB of additional space. You can test any individual strip using `--tiles 23`. A complete run assembles the calendar-only UQ forecast.

```bash
python calendar_entry.py --refit --workers 5 --output work/control
cp work/control/climx-uq-calendar.parquet work/forecast/
python compare_uq.py work/forecast --report work/uq-comparison.json
```

The comparison checks all rows of both files, inclusive calendar limits, ordered quantiles and exact identity of the temperature forecasts. It also counts every changed value for each precipitation index.

### Check year boundaries

This check calculates all 15 indices continuously over all 31,389 days for four cells and every realization. It compares the means and empirical quantiles to the saved files. A small absolute tolerance accommodates floating point summation across years for precipitation.

```bash
python continuity.py work/forecast --tile 34 --column 218 --report work/continuous.json
```

### Export daily weather

To export one seven-field NetCDF sample across the short final year, run the following command. Remove `--tile` and `--lon` for the complete grid. Remove `--first` and `--last` for all years. The member number is zero-based, 0 through 255. The last longitude index is exclusive.

```bash
python export_daily.py --weights weights --member 11 --first 2099 --last 2100 \
  --tile 15 --lon 115 119 --output work/member11.nc
python check_export.py work/member11.nc --report work/export-check.json
```

The check targets this specific crop. It compares precipitation, wind speed, humidity and pressure directly with the released donor maps. It independently estimates the local temperature response in double precision and compares minimum, mean and maximum temperatures within 0.0001 K. It verifies every timestamp, coordinate and weather value in the example.

For the corresponding calendar-only control realization, run both commands with the original weather schedule.

```bash
python export_daily.py --weights weights --calendar-only --member 11 --first 2099 --last 2100 \
  --tile 15 --lon 115 119 --output work/control11.nc
python check_export.py work/control11.nc --calendar-only --report work/control-check.json
```

## Reproduction results

The [full replay record](checks/replay.json) documents the source digests, timing and comparisons. The submitted wider-rainfall pair reuses the original emulator's daily-index evaluations for identical weather years. The independent refit recovered both schedules byte for byte. On the CPU described above, the full 48-strip inference took 4,292 seconds with five workers. Assembly and validation added 70 seconds. These measurements exclude input staging, refitting, standalone controls and uploads. The two UQ variants use the same computational procedure and differ in their donor plans. Only the wider-rainfall model was independently rerun on the full grid.

The full replay checked 713,318,400 predictions against the submitted pair. All rainfall statistics and day counts matched exactly. A total of 199 Main and 842 UQ temperature extrema differed by one or two float32 steps, at most 0.00006104 K. See the [per-index comparison](checks/forecast-comparison.json) and [independent run hashes](checks/replay-validation.json). Changing the number of BLAS threads in a controlled test changed the last digits of some temperature predictions. Fix the thread counts above before importing NumPy. The package does not adjust index values to force a byte match.

A second run from extracted code and freshly fitted parameters reproduced strips 0 and 23 of the full replay byte for byte. The separate calendar-only refit recovered its schedule exactly. On strip 23 it reproduced all but 24 of 13,374,720 UQ values exactly, with differences confined to temperature extrema within the same tolerance. Both versions were separately checked against source weather for a two-year, seven-field crop. The four-site continuous check covered all 31,389 days and 256 members of the wider-rainfall pair.
