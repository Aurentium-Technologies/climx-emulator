"""Confirm first and last daily maps of every staged year against their sources."""
from pathlib import Path
import argparse
import json
import numpy as np
from netCDF4 import Dataset
from inputs import (STAGE, DAYS, GRID, jobs, nc_path, check_stage, decoded_time,
                    check_calendar, daily_variable)
from verify import require

def compare():
    check_stage()
    result={}
    with Dataset(nc_path("test_forcings_ssp245")) as projection:
        lat,lon=projection["lat"][:],projection["lon"][:]
        dates=decoded_time(projection)
        check_calendar(dates)
    for scenario,field in jobs():
        hist=scenario=="reference"
        split="hist_train_1932_2014" if hist else "train_"+scenario
        path=STAGE/f"{scenario}_{field}.npy"
        staged=np.load(path,allow_pickle=False,mmap_mode="r")
        with Dataset(nc_path(split)) as original:
            np.testing.assert_array_equal(original["lat"][:],lat)
            np.testing.assert_array_equal(original["lon"][:],lon)
            days=decoded_time(original)
            if not hist:
                np.testing.assert_array_equal(days,dates)
            raw=daily_variable(original,field)
            first=1961 if hist else 2015
            years=np.array([d.year for d in days])
            for y in range(staged.shape[1]):
                ix=np.flatnonzero(years==first+y)
                length=DAYS-int(first+y==2100)
                require(len(ix)==length and np.all(np.diff(ix)==1),"Source calendar mismatch")
                for day in (0,length-1):
                    stored=staged[:,y,day,:,:].reshape(GRID)
                    source=np.asarray(raw[0,ix[day],:,:],dtype="f4")
                    require(np.isfinite(source).all(),"Nonfinite source")
                    np.testing.assert_array_equal(stored,source)
                if length<DAYS:
                    np.testing.assert_array_equal(staged[:,y,length],staged[:,y,length-1])
        result[path.name]=2*int(staged.shape[1])
        print(f"{path.name} checked {result[path.name]} full daily maps",flush=True)
    return dict(sample="First and last actual day of every year per staged field",
                per_source_maps=result,maps=sum(result.values()),
                cells_per_map=int(np.prod(GRID)),values=sum(result.values())*int(np.prod(GRID)),
                native_grid_matches=True,exact_float32_match=True,padding_checked=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    a=parser.parse_args()
    report=compare()
    a.report.write_text(json.dumps(report,indent=2)+"\n")
