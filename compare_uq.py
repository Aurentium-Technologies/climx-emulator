"""Confirm the two UQ entries differ only in their precipitation forecasts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from verify import COLUMNS, LEVELS, UQ_COLUMNS, YEARS, SIZE, DAYS, block, inspect_file, require, digest

def compare(folder):
    paths=[folder/n for n in ["climx-uq-calendar.parquet","climx-uq.parquet"]]
    result={"rows":YEARS*SIZE,"members":256,"levels":list(LEVELS),
            "columns":len(UQ_COLUMNS)+1,"temperature_forecasts_compared":0,
            "different_values_by_index":{k:0 for k in COLUMNS}}
    with pq.ParquetFile(paths[0]) as base,pq.ParquetFile(paths[1]) as wide:
        for f in (base,wide):
            inspect_file(f,UQ_COLUMNS)
        for year in range(YEARS):
            a,b=[block(x,year).reshape(len(COLUMNS),len(LEVELS),SIZE) for x in (base,wide)]
            for forecast in [a,b]:
                require(forecast.min()>=0,"Negative prediction")
                require(np.all(forecast[:,1:]>=forecast[:,:-1]),"Quantile ordering")
                for i,k in enumerate(COLUMNS):
                    if k in DAYS:
                        require(forecast[i].max()<=365-int(year==85),"Calendar bound")
            np.testing.assert_array_equal(a[:9],b[:9])
            result["temperature_forecasts_compared"]+=int(a[:9].size)
            for key,x,y in zip(COLUMNS,a,b):
                result["different_values_by_index"][key]+=int(np.count_nonzero(x!=y))
            if year%20==19:
                print("Years checked",year+1,flush=True)
    require(all(result["different_values_by_index"][k]>0 for k in COLUMNS[9:]),"Missing rainfall change")
    result["calendar_only_and_wide_temperature_identical"]=True
    result["files"]={f.name:dict(bytes=f.stat().st_size,sha256=digest(f)) for f in paths}
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    report=compare(a.folder)
    a.report.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
