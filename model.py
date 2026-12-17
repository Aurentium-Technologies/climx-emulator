"""Daily ClimX weather analog emulator trained on the released scenarios."""
from dataclasses import dataclass

import numpy as np
import xarray as xr
from netCDF4 import Dataset
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls

from inputs import (DAYS, GRID, SCENARIOS, STAGE, STRIPS, TEST, TILE_HEIGHT, YEARS,
                    daily_variable, decoded_time, nc_path)

MONTH_STARTS = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, DAYS])
MONTH_CENTERS = (MONTH_STARTS[:-1] + MONTH_STARTS[1:] - 1) / 2
MONTH_WEIGHTS = np.stack([
    np.interp(np.arange(DAYS), MONTH_CENTERS, basis, period=DAYS)
    for basis in np.eye(12)
], axis=1)
GHG = ("CO2_LBC", "CH4_LBC", "N2O_LBC")
TEMPERATURE = ("tas", "tasmax", "tasmin")


def configuration():
    file = nc_path("test_forcings_ssp245")
    with Dataset(file) as dataset:
        if tuple(dataset["forcing_scenario"][:]) != (TEST,):
            raise ValueError("Unexpected test forcing label")
        return np.asarray(dataset["lat"][:]), np.asarray(dataset["lon"][:]), decoded_time(dataset)


def forcing_matrix(times=(2.0, 12.0, 50.0)):
    def gases(file):
        with Dataset(nc_path(file)) as data:
            return np.column_stack([np.asarray(data[name][0], dtype=np.float64) for name in GHG])

    historical = gases("hist_train_1932_2014")
    reference = historical[0]
    matrices = {}
    for scenario in (*SCENARIOS, TEST):
        split = f"test_forcings_{scenario}" if scenario == TEST else f"train_{scenario}"
        series = np.concatenate((historical, gases(split)))
        forcing = 5.35 * np.log(series[:, 0] / reference[0])
        forcing += np.sqrt(1e9) * ((np.sqrt(series[:, 1:]) - np.sqrt(reference[1:])) @ [0.036, 0.12])
        responses = []
        for time_constant in times:
            retention = np.exp(-1 / time_constant)
            smoothed = np.empty_like(forcing)
            smoothed[0] = forcing[0]
            for year in range(1, len(forcing)):
                smoothed[year] = retention * smoothed[year - 1] + (1 - retention) * forcing[year]
            responses.append(smoothed[-len(YEARS):])
        matrices[scenario] = np.stack(responses, axis=1)
    return matrices


def global_temperature(scenario):
    lat, _, _ = configuration()
    weights = np.cos(np.deg2rad(lat))
    weights /= weights.sum() * GRID[1]
    source = np.load(STAGE / f"{scenario}_tas.npy", mmap_mode="r")
    result = np.zeros(len(YEARS), dtype=np.float64)
    for tile in range(STRIPS):
        strip = source[tile]
        daily = np.einsum(
            "ydij,i->yd", strip, weights[tile * TILE_HEIGHT:(tile + 1) * TILE_HEIGHT],
            dtype=np.float64,
        )
        result[:-1] += daily[:-1].mean(axis=1)
        result[-1] += daily[-1, :-1].mean()
    return result


def fit_forcing(sources, matrices, adjust_common_response=False, ridge=0.001):
    design = np.concatenate([matrices[scenario] for scenario in sources])
    truth = np.concatenate([global_temperature(scenario) for scenario in sources])
    center, mean = design.mean(axis=0), truth.mean()
    regularization = np.sqrt(len(truth) * ridge) * np.eye(design.shape[1])
    coefficients = nnls(
        np.concatenate((design - center, regularization)),
        np.concatenate((truth - mean, np.zeros(design.shape[1]))),
    )[0]
    driver = {scenario: (x - center) @ coefficients + mean for scenario, x in matrices.items()}
    if adjust_common_response:
        residuals = truth.reshape(len(sources), len(YEARS)) - np.stack([driver[s] for s in sources])
        common_response = gaussian_filter1d(residuals.mean(axis=0), sigma=6, mode="nearest")
        driver = {scenario: values + common_response for scenario, values in driver.items()}
    return driver, coefficients


def low_discrepancy(members):
    """Nested stratified quantiles at power-of-two ensemble sizes."""
    quantiles = np.zeros(members, dtype=np.float64)
    for index in range(members):
        value, place = index, 0.5
        while value:
            quantiles[index] += place * (value & 1)
            place *= 0.5
            value >>= 1
    return quantiles + 0.5 / (2 ** int(np.ceil(np.log2(members))))


@dataclass(frozen=True)
class AnalogPlan:
    sources: tuple[str, ...]
    target: str
    source_warming: np.ndarray
    target_warming: np.ndarray
    analogs: np.ndarray
    scale_temperature: float
    scale_precipitation: float
    daily_warming: np.ndarray


def make_plan(sources, target, driver, members, warming_width, year_width, temperature, precipitation, state_spacing=0.0):
    if target in sources or not members or warming_width <= 0 or year_width <= 0:
        raise ValueError("Invalid evaluation split or ensemble specification")
    source_warming = np.concatenate([driver[s][:85] for s in sources])
    source_years = np.tile(YEARS[:85], len(sources))
    target_warming = driver[target]
    order = np.argsort(source_years, kind="stable")
    quantiles = low_discrepancy(members)

    def select(warming, years):
        warming_delta = (source_warming[order, None] - warming) / warming_width
        time_delta = (source_years[order, None] - years) / year_width
        distance = warming_delta ** 2 + time_delta ** 2
        weight = np.exp(-0.5 * (distance - distance.min(axis=0)))
        distribution = np.cumsum(weight, axis=0)
        distribution /= distribution[-1]
        return np.stack([order[np.searchsorted(column, quantiles)] for column in distribution.T], axis=1)

    if state_spacing:
        minimum = np.floor(target_warming.min() / state_spacing)
        maximum = np.ceil(target_warming.max() / state_spacing)
        state_warming = np.arange(minimum, maximum + 1) * state_spacing
        nearby = np.argsort(np.abs(target_warming[:, None] - state_warming), axis=0)[:7]
        state_years = YEARS[nearby].mean(axis=0)
        pool = select(state_warming, state_years)
        upper = np.searchsorted(state_warming, target_warming).clip(1, len(state_warming) - 1)
        lower = upper - 1
        fractions = (target_warming - state_warming[lower]) / state_spacing
        high_counts = np.rint(members * fractions).astype(int).clip(0, members)
        analogs = np.empty((members, len(YEARS)), dtype=np.int16)
        daily_warming = np.empty(analogs.shape)
        for year, n_high in enumerate(high_counts):
            n_low = members - n_high
            draw = np.concatenate((pool[:n_low, lower[year]], pool[:n_high, upper[year]]))
            state = np.repeat(state_warming[[lower[year], upper[year]]], [n_low, n_high])
            # Cycle member assignments so weather changes between adjacent years.
            rotation = (17 * year) % members
            analogs[:, year] = np.roll(draw, rotation)
            daily_warming[:, year] = np.roll(state, rotation)
    else:
        analogs = select(target_warming, YEARS)
        daily_warming = np.broadcast_to(target_warming, analogs.shape)
    return AnalogPlan(tuple(sources), target, source_warming, target_warming, analogs,
                      temperature, precipitation, daily_warming)


def read_tile(sources, variables, tile):
    """Source axes are scenario-year, day of year, flattened grid cell."""
    result = {}
    start = tile * TILE_HEIGHT
    stop = start + TILE_HEIGHT
    for name in variables:
        strips = []
        for scenario in sources:
            path = STAGE / f"{scenario}_{name}.npy"
            if path.is_file():
                strips.append(np.load(path, mmap_mode="r")[tile, :85].reshape(85, DAYS, -1))
            else:
                # The three daily fields outside the leaderboard have a bounded-memory
                # inference path directly from the official training files.
                with Dataset(nc_path(f"train_{scenario}")) as data:
                    field = daily_variable(data, name)
                    values = np.empty((85, DAYS, TILE_HEIGHT * GRID[1]), dtype=np.float32)
                    for year in range(85):
                        begin = year * DAYS
                        values[year] = field[0, begin:begin + DAYS, start:stop, :].reshape(DAYS, -1)
                strips.append(values)
        result[name] = np.concatenate(strips)
    return result


def read_reference(tile, lat, lon):
    start = tile * TILE_HEIGHT
    return xr.Dataset(
        {
            name: (("time", "lat", "lon"),
                   np.load(STAGE / f"reference_{name}.npy", mmap_mode="r")[tile].reshape(-1, TILE_HEIGHT, GRID[1]),
                   {"units": "kg m-2 s-1" if name == "pr" else "K"})
            for name in ("tasmax", "tasmin", "pr")
        },
        coords={
            "time": xr.cftime_range("1961-01-01T12:00:00", periods=30 * DAYS, calendar="noleap"),
            "lat": lat[start:start + TILE_HEIGHT], "lon": lon,
        },
    )


def fit_response(weather, warming):
    """Estimate smooth seasonal changes in temperature and precipitation amount."""
    rate = (warming - warming.mean()).astype(np.float32)
    rate /= np.dot(rate, rate)
    response = {}
    for name, values in weather.items():
        if name not in (*TEMPERATURE, "pr"):
            continue
        months = []
        for start, stop in zip(MONTH_STARTS[:-1], MONTH_STARTS[1:], strict=True):
            averages = values[:, start:stop, :].mean(axis=1)
            if name == "pr":
                averages = np.log(np.maximum(0.1, averages * 86400))
            months.append(rate @ averages)
        seasons = np.stack(months)
        seasons = 0.25 * np.roll(seasons, 1, axis=0) + 0.5 * seasons + 0.25 * np.roll(seasons, -1, axis=0)
        if name == "pr":
            seasons = seasons.clip(-0.35, 0.35)
        response[name] = MONTH_WEIGHTS.astype(np.float32) @ seasons
    return response


def predict_daily(weather, response, plan, members, years, days=slice(None)):
    """Use the same analog for every cell and variable, then adjust its daily fields."""
    analogs = np.atleast_1d(plan.analogs[members, years])
    change = (plan.daily_warming[members, years] - plan.source_warming[analogs]).astype(np.float32)
    output = {}
    for name, values in weather.items():
        prediction = values[analogs, days, :]
        if name in TEMPERATURE:
            prediction += (plan.scale_temperature * change)[..., None, None] * response[name][days]
        elif name == "pr" and plan.scale_precipitation:
            prediction *= np.exp((plan.scale_precipitation * change)[..., None, None] * response[name][days])
        output[name] = prediction
    if all(name in output for name in TEMPERATURE):
        np.maximum(output["tasmax"], output["tas"], out=output["tasmax"])
        np.minimum(output["tasmin"], output["tas"], out=output["tasmin"])
    return output
