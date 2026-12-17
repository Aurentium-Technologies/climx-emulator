"""Recompute the calendar-only UQ entry with the original 256 aligned weather members."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace,asdict
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from assemble import assemble_one
from fit import WEIGHTS,load_plans,pair
from inputs import ROOT,STRIPS,SCENARIOS,TEST,check_calendar,check_stage
from model import configuration,fit_forcing,forcing_matrix,make_plan
from predict import compute,INDEX_DIGEST,METADATA_DIGEST
from verify import UQ_COLUMNS,digest,require

ORIGINAL_SHA="cc6f9fc67595a95825a0252f1f2bf6269cd81d829cb62d3912dcde9c839fdb64"
FILENAME="climx-uq-calendar.parquet"

def original_plan(folder=WEIGHTS):
    saved=folder/"calendar_plan.npz"
    require(digest(saved)==ORIGINAL_SHA,"Unexpected calendar-only donor plan")
    temperature,rain=load_plans(folder)
    with np.load(saved,allow_pickle=False) as z:
        original=replace(temperature,analogs=z["analogs"],daily_warming=z["daily_warming"])
        for k,v in vars(original).items():
            np.testing.assert_array_equal(z[k],v)
    # All temperature draws in the two models must be identical up to permutation.
    paired=pair(original,rain)
    for k,v in vars(paired).items():
        np.testing.assert_array_equal(v,getattr(temperature,k))
    return original

def refit(original):
    driver,_=fit_forcing(SCENARIOS,forcing_matrix(),adjust_common_response=True,ridge=.001)
    plan=make_plan(SCENARIOS,TEST,driver,256,.45,22.,1.,0.,.30)
    for key,value in vars(plan).items():
        if np.asarray(value).dtype.kind=="f":
            np.testing.assert_allclose(value,getattr(original,key),rtol=0,atol=1.e-10)
        else:
            np.testing.assert_array_equal(value,getattr(original,key))
    return plan

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=WEIGHTS)
    parser.add_argument("--output",type=Path,required=True,help="Choose a new directory")
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--refit",action="store_true",help="Refit original plan and validate all controls")
    parser.add_argument("--tiles",type=int,nargs="+",help="Optional subset for a test run")
    args=parser.parse_args()
    tiles=list(range(STRIPS)) if args.tiles is None else args.tiles
    require(args.workers>0 and len(tiles)==len(set(tiles)) and min(tiles)>=0 and max(tiles)<STRIPS,
            "Invalid workers or tile list")
    require(digest(ROOT/"official/indices_xclim.py")==INDEX_DIGEST and
            digest(ROOT/"official/index_metadata.py")==METADATA_DIGEST,"Official index files changed")
    check_stage()
    days=check_calendar(configuration()[2])
    plan=original_plan(args.weights)
    if args.refit:
        plan=refit(plan)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez(args.output/"calendar_plan.npz",**asdict(plan))
    record=dict(members=256,days=days.tolist(),plan=digest(args.output/"calendar_plan.npz"),
                refitted=args.refit,strips={},workers=args.workers)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        tasks=[pool.submit(compute,t,(plan,plan),args.output) for t in tiles]
        for j,future in enumerate(as_completed(tasks),1):
            v=future.result()
            record["strips"][v["file"]]=v
            print(f"{j}/{len(tasks)} {v['file']} complete",flush=True)
    if len(tiles)==STRIPS:
        assemble_one(args.output,args.output,"uq",UQ_COLUMNS,"quantiles")
        dest=args.output/FILENAME
        (args.output/"climx-uq.parquet").rename(dest)
        record["uq"]=dict(file=dest.name,sha256=digest(dest),bytes=dest.stat().st_size)
    record["seconds"]=round(time.monotonic()-start,2)
    (args.output/"calendar-run.json").write_text(json.dumps(record,indent=2)+"\n")

if __name__=="__main__":
    run()
