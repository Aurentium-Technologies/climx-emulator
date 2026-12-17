"""Evaluate the pinned ClimX functions on daily draws and reduce over members."""
import numpy as np
import xarray as xr

from official import indices_xclim
from verify import COLUMNS as CLIMX_INDEX_COLUMNS, LEVELS

UNITS = dict(tas="K", tasmax="K", tasmin="K", pr="kg m-2 s-1")
REFERENCE_INDICES = frozenset(("WSDI", "CSDI", "R95p"))

def official_indices(daily, prior_pr, days, reference, latitude, longitude, names=CLIMX_INDEX_COLUMNS):
    """Apply unmodified ClimX functions to a batch of independent weather years."""
    height, width = len(latitude), len(longitude)
    series = len(next(iter(daily.values())))
    coords = {
        "time": xr.cftime_range("2015-01-01T12:00:00", periods=days, calendar="noleap"),
        "lat": latitude, "lon": longitude,
    }
    data = xr.Dataset(
        {name: (("series", "time", "lat", "lon"), values.reshape(series, days, height, width),
                {"units": UNITS[name]}) for name, values in daily.items()},
        coords=coords,
    )
    output = np.empty((len(names), series, height, width), dtype=np.float64)
    for i, name in enumerate(names):
        index = indices_xclim.SELECTED_INDICES[name]
        if name == "Rx5day" and prior_pr is not None:
            if prior_pr.shape != (series, 4, height * width):
                raise ValueError("Each simulated year needs the last four rain maps from the prior year")
            precipitation = np.concatenate((prior_pr, daily["pr"]), axis=1).reshape(series, days + 4, height, width)
            padded = xr.Dataset(
                {"pr": (("series", "time", "lat", "lon"), precipitation, {"units": UNITS["pr"]})},
                coords={**coords, "time": xr.cftime_range("2014-12-28T12:00:00", periods=days + 4, calendar="noleap")},
            )
            annual = index(padded).isel(time=slice(1, None)).max("time")
        elif name in ("TXx", "TNn", "Rx5day"):
            values = index(data)
            annual = values.min("time") if name == "TNn" else values.max("time")
        else:
            options = {"historical_data_path": reference} if name in REFERENCE_INDICES else {}
            annual = index(data, **options).isel(time=0, drop=True)
        output[i] = annual.transpose("series", "lat", "lon").values
    if not np.isfinite(output).all():
        raise ValueError("A daily realization produced nonfinite annual indices")
    return output


def quantiles_across_members(samples):
    """Linear empirical quantiles along the member axis of (index, member, cell)."""
    ordered = np.sort(samples, axis=1)
    members = samples.shape[1]
    positions = np.asarray(LEVELS, dtype=np.float32) * (members - 1)
    lower = np.floor(positions).astype(np.intp)
    upper = np.ceil(positions).astype(np.intp)
    fraction = (positions - lower).astype(np.float32)
    low = ordered[:, lower, :]
    high = ordered[:, upper, :]
    return low * (1.0 - fraction)[None, :, None] + high * fraction[None, :, None]


