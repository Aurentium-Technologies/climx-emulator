"""Compare the two-year example against donor fields and a separate float64 calculation."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from inputs import (STAGE, SCENARIOS, DAYS, TARGET_VARIABLES, nc_path, daily_variable,
                    decoded_time)
from fit import load_plans, WEIGHTS
from verify import digest, require

def independent_slope(variable, warming):
    # Crop the stage before doing any averaging. Compute temperatures in float64
    # to avoid depending on the production matrix multiplication implementation.
    data=[]
    for scenario in SCENARIOS:
        y=np.load(STAGE/f"{scenario}_{variable}.npy",mmap_mode="r",allow_pickle=False)
        data.append(y[15,:85,:,:,115:119].astype("f8").reshape(85,DAYS,16))
    bulk=np.concatenate(data)
    rate=warming-warming.mean()
    denom=np.sum(rate*rate)
    edges=np.r_[0,np.cumsum([31,28,31,30,31,30,31,31,30,31,30,31])]
    month=[]
    for start,end in zip(edges[:-1],edges[1:]):
        block=bulk[:,start:end].mean(axis=1)
        month.append(((block-block.mean(axis=0))*rate[:,None]).sum(axis=0)/denom)
    monthly=np.array(month)
    smooth=(np.roll(monthly,1,axis=0)+2*monthly+np.roll(monthly,-1,axis=0))/4
    centers=(edges[1:]+edges[:-1]-1)/2
    return np.stack([np.interp(np.arange(DAYS),centers,col,period=DAYS)
                     for col in smooth.T],axis=1).reshape(DAYS,4,4)

def check(path,weights,calendar_only=False):
    result=dict(member=11,latitude_rows=[60,61,62,63],longitude_columns=[115,116,117,118],
                calendar_days=729,fields=list(TARGET_VARIABLES),training_years={},max_abs={})
    if calendar_only:
        from calendar_entry import original_plan
        heat=rain=original_plan(weights)
        heat_sha=rain_sha=digest(weights/"calendar_plan.npz")
    else:
        heat,rain=load_plans(weights)
        heat_sha=digest(weights/"analog_plan.npz")
        rain_sha=digest(weights/"rain_plan.npz")
    result["calendar_only"]=calendar_only
    scaled=("tas","tasmin","tasmax")
    slopes={name:independent_slope(name,heat.source_warming) for name in scaled}
    with ExitStack() as stack:
        ref=stack.enter_context(Dataset(nc_path("test_forcings_ssp245")))
        f=stack.enter_context(Dataset(path))
        require(f.member==11 and f.scenario=="ssp245","Use the example from the README")
        require(f.temperature_schedule_sha256==heat_sha and f.rain_schedule_sha256==rain_sha,
                "Wrong weather schedules")
        np.testing.assert_array_equal(f["lat"][:],ref["lat"][60:64])
        np.testing.assert_array_equal(f["lon"][:],ref["lon"][115:119])
        np.testing.assert_array_equal(decoded_time(f),decoded_time(ref)[-729:])
        files=[stack.enter_context(Dataset(nc_path("train_"+s))) for s in SCENARIOS]
        for t,n in [(84,365),(85,364)]:
            wanted={}
            source_map={}
            for name in TARGET_VARIABLES:
                plan=rain if name=="pr" else heat
                src=int(plan.analogs[11,t])
                s,y=divmod(src,85)
                source_map[name]=[SCENARIOS[s],2015+y]
                var=daily_variable(files[s],name)
                data=np.asarray(var[0,y*DAYS:y*DAYS+n,60:64,115:119],dtype="f8")
                require(var.units==f[name].units and np.isfinite(data).all(),"Units or donor mismatch")
                if name in scaled:
                    data+=(plan.daily_warming[11,t]-plan.source_warming[src])*slopes[name][:n]
                wanted[name]=data
            wanted["tasmax"]=np.maximum(wanted["tasmax"],wanted["tas"])
            wanted["tasmin"]=np.minimum(wanted["tasmin"],wanted["tas"])
            result["training_years"][str(2015+t)]=source_map
            for name,expected in wanted.items():
                actual=f[name][(t-84)*DAYS:(t-84)*DAYS+n]
                require(not np.ma.getmaskarray(actual).any() and np.isfinite(actual).all(),"Missing value")
                diff=float(np.abs(expected-actual).max())
                result["max_abs"][name]=max(result["max_abs"].get(name,0.),diff)
                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-4 if name in scaled else 0)
            print("Verified seven fields in",2015+t,flush=True)
    result["checked_values"]=729*16*len(TARGET_VARIABLES)
    result["temperature_tolerance_K"]=1e-4
    result["other_fields_exact_match"]=True
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export",type=Path)
    parser.add_argument("--weights",type=Path,default=WEIGHTS)
    parser.add_argument("--calendar-only",action="store_true")
    parser.add_argument("--report",type=Path,required=True)
    a=parser.parse_args()
    record=check(a.export,a.weights,a.calendar_only)
    a.report.write_text(json.dumps(record,indent=2)+"\n")
    print(record["max_abs"])
