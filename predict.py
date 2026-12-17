"""Stream daily weather through the official indices, reducing each ensemble once."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import os
import time

import numpy as np

from annual import official_indices,quantiles_across_members
from fit import load_plans, WEIGHTS, PLANS
from inputs import ROOT, STRIPS, TILE_HEIGHT, GRID, check_calendar, check_stage
from model import TEMPERATURE, configuration, read_tile, read_reference, fit_response, predict_daily
from official import indices_xclim
from verify import N, COLUMNS, LEVELS, digest, require

INDEX_DIGEST = '37c1826584bca4c3c815e2128741f5af9026c41deda0b19c6a27cfe2311b44c2'
METADATA_DIGEST = '24fbef759b4cb2c2f5acf3982f3f56a2598aec3f404db6f17b5733cde7af7267'

def boundary(rain, plan, reference):
    """Evaluate the four five-day windows spanning each Dec–Jan boundary."""
    donors = plan.analogs.astype('i8')
    pairs,back = np.unique((donors[:,:-1]*255 + donors[:,1:]).ravel(),return_inverse=True)
    values = np.empty((len(pairs),TILE_HEIGHT,GRID[1]),'f4')
    for i in range(0,len(pairs),384):
        k=pairs[i:i+384]
        first=rain['pr'][k%255,:4]
        prior=rain['pr'][k//255,-4:]
        out=official_indices({'pr':first}, prior, 4, reference, reference.lat.values,
                             reference.lon.values, names=('Rx5day',))
        values[i:i+len(k)] = out[0]
    return values,back.reshape(N,85)

def group(tile, reference, plan, is_rain, mean, quantiles):
    """Repeated daily years are identical. Expand exact multiplicities before reduction."""
    names=COLUMNS[9:] if is_rain else COLUMNS[:9]
    sl=slice(9,None) if is_rain else slice(0,9)
    weather=read_tile(plan.sources,('pr',) if is_rain else TEMPERATURE,tile)
    if is_rain:
        require(plan.scale_precipitation==0,'Rain cache expects unscaled, whole donor years')
        response={}
        edges,transition=boundary(weather,plan,reference)
    else:
        response=fit_response(weather,plan.source_warming)
    for days,years in ((365,np.arange(85)), (364,np.array([85]))):
        members=np.tile(np.arange(N),len(years))
        times=np.repeat(years,N)
        keys=[plan.analogs[members,times]]
        if not is_rain:
            keys.append(plan.daily_warming[members,times])
        _,first,reverse=np.unique(np.column_stack(keys),axis=0,return_index=True,return_inverse=True)
        lookup=reverse.reshape(len(years),N)
        stats=np.empty((len(names),len(first),TILE_HEIGHT,GRID[1]),'f4' if is_rain else 'f8')
        for i in range(0,len(first),32):
            rows=first[i:i+32]
            daily=predict_daily(weather,response,plan,members[rows],times[rows],slice(0,days))
            stats[:,i:i+len(rows)]=official_indices(
                daily,None,days,reference,reference.lat.values,reference.lon.values,names=names)
        for t,indices in zip(years,lookup):
            values=stats[:,indices]
            if is_rain and t>0:
                # Rx5day is the maximum over internal and crossing windows.
                values[0]=np.maximum(values[0],edges[transition[:,t-1]])
            mean[sl,t]=values.mean(axis=1,dtype='f8')
            samples=values.astype('f4',copy=False).reshape(len(names),N,-1)
            quantiles[sl,:,t]=quantiles_across_members(samples).reshape(
                len(names),len(LEVELS),TILE_HEIGHT,GRID[1])

def compute(tile, plans, folder):
    start=time.monotonic()
    lat,lon,_=configuration()
    indices_xclim._PERCENTILE_CACHE.clear()
    reference=read_reference(tile,lat,lon)
    mean=np.empty((len(COLUMNS),86,TILE_HEIGHT,GRID[1]),'f4')
    q=np.empty((len(COLUMNS),len(LEVELS),86,TILE_HEIGHT,GRID[1]),'f4')
    for is_rain,plan in enumerate(plans):
        group(tile,reference,plan,bool(is_rain),mean,q)
    require(np.isfinite(mean).all() and np.isfinite(q).all() and
            np.all(q[:,1:]>=q[:,:-1]),f'Invalid output in strip {tile}')
    path=folder/f'strip-{tile:02d}.npz'
    pending=path.with_suffix('.pending')
    with pending.open('xb') as stream:
        np.savez(stream,mean=mean,quantiles=q)
    pending.replace(path)
    return dict(file=path.name,sha256=digest(path),seconds=round(time.monotonic()-start,2))

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=WEIGHTS)
    parser.add_argument('--output',type=Path,required=True,help='A new folder for all 48 strips')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--tiles',type=int,nargs='+',help='Optional limited test, from 0 through 47')
    a=parser.parse_args()
    selected=list(range(STRIPS)) if a.tiles is None else a.tiles
    require(len(set(selected))==len(selected) and min(selected)>=0 and max(selected)<STRIPS,
            'Invalid strip list')
    require(a.workers>0,'Worker count must be positive')
    require(digest(ROOT/'official/indices_xclim.py')==INDEX_DIGEST and
            digest(ROOT/'official/index_metadata.py')==METADATA_DIGEST,'Official index files changed')
    check_stage()
    counts=check_calendar(configuration()[2])
    models=load_plans(a.weights)
    a.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    metadata=dict(members=N,days=counts.tolist(),workers=a.workers,
                  weights={f:digest(a.weights/f) for f in PLANS},strips={},
                  source={f:digest(ROOT/f) for f in ('inputs.py','predict.py','annual.py','model.py',
                          'fit.py','verify.py','official/indices_xclim.py','official/index_metadata.py')})
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn')) as pool:
        tasks=[pool.submit(compute,t,models,a.output) for t in selected]
        for i,task in enumerate(as_completed(tasks),1):
            result=task.result()
            metadata['strips'][result['file']]=result
            metadata['seconds']=round(time.monotonic()-start,2)
            tmp=a.output/'run.pending'
            tmp.write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')
            tmp.replace(a.output/'run.json')
            print(f'{i}/{len(tasks)} {result["file"]} {result["seconds"]} s, elapsed {metadata["seconds"]} s',flush=True)

if __name__=='__main__':
    run()
