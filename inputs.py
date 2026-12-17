"""Stage the official files, or check an existing stage without modifying it."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import os
import numpy as np
from netCDF4 import Dataset, num2date
from verify import SHAPE as GRID, digest, require

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('CLIMX_DATA',ROOT/'climx-data'/'full')).resolve()
STAGE = Path(os.environ.get('CLIMX_STAGE',ROOT/'work'/'stage')).resolve()
PREFIX = 'NorESM2-MM_r1i1p1f1_with_forcing_'
SCENARIOS = ('ssp126','ssp370','ssp585')
TEST = 'ssp245'
YEARS = np.arange(2015,2101)
DAYS = 365
TILE_HEIGHT = 4
STRIPS = GRID[0]//TILE_HEIGHT
INDEX_VARS = ('tas','tasmax','tasmin','pr')
REFERENCE_VARS = ('tasmax','tasmin','pr')
OTHER = ('huss','psl','sfcWind')
TARGET_VARIABLES = ('huss','pr','psl','sfcWind','tas','tasmax','tasmin')

def nc_path(split):
    return DATA/f'{PREFIX}{split}.nc'

def decoded_time(data):
    t=data['time']
    return num2date(t[:], t.units, t.calendar)

def check_calendar(dates):
    y, counts=np.unique([d.year for d in dates],return_counts=True)
    require(len(dates)==31389 and np.array_equal(y,YEARS),'Unexpected projection time axis')
    require(counts.tolist()==[DAYS]*85+[364],'Unexpected final year length')
    require(dates[0].month==1 and dates[0].day==1 and dates[-1].month==12 and dates[-1].day==30,
            'Dates do not match the release')
    require(all((b-a).total_seconds()==86400 for a,b in zip(dates,dates[1:])),
            'Dates must be contiguous')
    return counts

def daily_variable(data, key):
    a=data[key]
    require(a.dimensions==('forcing_scenario','time','lat','lon') and
            a.shape[0]==1 and a.shape[2:]==GRID, f'Incompatible variable {key}')
    a.set_auto_mask(False)
    return a

def jobs():
    return [(s,k) for s in (*SCENARIOS,'reference')
            for k in (REFERENCE_VARS if s=='reference' else INDEX_VARS)]

def check_sources(hash_files):
    files=json.loads((ROOT/'inputs.json').read_text())['files']
    for item in files:
        f=DATA/Path(item['path']).name
        require(f.stat().st_size==item['bytes'], f'Unexpected size {f.name}')
        if hash_files:
            require(digest(f)==item['sha256'], f'Input digest mismatch {f.name}')
        with Dataset(f) as ds:
            if '_hist_train_' not in f.name:
                check_calendar(decoded_time(ds))
            require(np.all(np.diff(ds['lat'][:])>0) and np.all(np.diff(ds['lon'][:])>0),
                    'Unexpected native grid order')
        print('Checked', f.name,flush=True)

def stage_one(job):
    scenario,field=job
    dest=STAGE/f'{scenario}_{field}.npy'
    require(not dest.exists(),f'Use a new CLIMX_STAGE directory. Found {dest.name}')
    split='hist_train_1932_2014' if scenario=='reference' else 'train_'+scenario
    with Dataset(nc_path(split)) as ds:
        dates=decoded_time(ds)
        if scenario=='reference':
            ids=np.flatnonzero([1961<=d.year<=1990 for d in dates])
            require(len(ids)==DAYS*30 and np.all(np.diff(ids)==1),'Check reference period')
            offset=int(ids[0])
            counts=[DAYS]*30
        else:
            require(tuple(ds['forcing_scenario'][:])==(scenario,), 'Incorrect source label')
            counts=check_calendar(dates)
            offset=0
        source=daily_variable(ds,field)
        tmp=dest.with_suffix('.pending')
        target=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',
                                         shape=(STRIPS,len(counts),DAYS,TILE_HEIGHT,GRID[1]))
        for year,n in enumerate(counts):
            raw=np.asarray(source[0,offset:offset+n],dtype='f4')
            require(np.isfinite(raw).all(),f'Nonfinite daily data in {split}/{field}')
            target[:,year,:n]=raw.reshape(n,STRIPS,TILE_HEIGHT,GRID[1]).transpose(1,0,2,3)
            if n<DAYS:
                # Shape padding is excluded from fitting. 2100 is never a donor year.
                target[:,year,n:]=target[:,year,n-1:n]
            offset+=n
        target.flush()
        del target
    tmp.replace(dest)
    return dest.name

def check_stage(hash_files=False):
    result={}
    for s,k in jobs():
        path=STAGE/f'{s}_{k}.npy'
        shape=(STRIPS,30 if s=='reference' else 86,DAYS,TILE_HEIGHT,GRID[1])
        a=np.load(path,allow_pickle=False,mmap_mode='r')
        require(a.dtype==np.float32 and a.shape==shape, f'Staged data mismatch {path.name}')
        if hash_files:
            result[path.name]=digest(path)
            print('Hashed',path.name,flush=True)
    return result

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('stage','check','hash'))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--report',type=Path)
    args=p.parse_args()
    check_sources(args.mode!='check')
    if args.mode=='stage':
        STAGE.mkdir(parents=True,exist_ok=False)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name in pool.map(stage_one,jobs()):
                print('Staged',name,flush=True)
    result=check_stage(args.mode!='check')
    if args.report:
        require(bool(result),'Use stage or hash mode for a report')
        args.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Input checks passed',flush=True)

if __name__=='__main__':
    run()
