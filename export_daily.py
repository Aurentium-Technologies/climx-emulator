"""Export one complete seven-field realization, or a crop, from the submitted model."""
import argparse
from contextlib import ExitStack
from pathlib import Path

from netCDF4 import Dataset, date2num
import numpy as np

from fit import WEIGHTS, load_plans
from inputs import (GRID, DAYS, STRIPS, TILE_HEIGHT, TARGET_VARIABLES, OTHER, INDEX_VARS,
                    check_calendar, check_stage, nc_path, daily_variable)
from model import TEMPERATURE, configuration, read_tile, fit_response, predict_daily
from verify import N, require, digest

def metadata(f, time, lat, lon, exemplar, member, weights):
    f.Conventions='CF-1.8'
    f.scenario='ssp245'
    f.member=int(member)
    f.title='ClimX paired analog daily realization'
    f.temperature_schedule_sha256=digest(weights/'analog_plan.npz')
    f.rain_schedule_sha256=digest(weights/'rain_plan.npz')
    for name,values,units in [('lat',lat,'degrees_north'),('lon',lon,'degrees_east')]:
        f.createDimension(name,len(values))
        c=f.createVariable(name,values.dtype,(name,))
        c.units=units
        c[:]=values
    f.createDimension('time',len(time))
    c=f.createVariable('time','f8',('time',))
    c.units='days since 2015-01-01 12:00:00'
    c.calendar='noleap'
    c[:]=date2num(time,c.units,c.calendar)
    for name in TARGET_VARIABLES:
        v=f.createVariable(name,'f4',('time','lat','lon'),zlib=True,complevel=1,
                           chunksizes=(32,TILE_HEIGHT,len(lon)))
        for attr in ('units','standard_name','long_name'):
            if hasattr(exemplar[name],attr):
                setattr(v,attr,getattr(exemplar[name],attr))

def export(args):
    check_stage()
    if args.calendar_only:
        from calendar_entry import original_plan
        heat=rain=original_plan(args.weights)
    else:
        heat,rain=load_plans(args.weights)
    lat,lon,time=configuration()
    counts=check_calendar(time)
    years=range(args.first-2015,args.last-2015+1)
    require(0<=args.member<N,'Invalid member')
    require(2015<=args.first<=args.last<=2100,'Invalid year range')
    tiles=range(STRIPS) if args.tile is None else [args.tile]
    require(min(tiles)>=0 and max(tiles)<STRIPS,'Invalid latitude strip')
    rows=slice(min(tiles)*TILE_HEIGHT,(max(tiles)+1)*TILE_HEIGHT)
    cols=slice(*args.lon)
    require(0<=cols.start<cols.stop<=GRID[1],'Invalid longitude range')
    dates=time[years.start*DAYS:years.stop*DAYS]
    tmp=args.output.with_suffix(args.output.suffix+'.pending')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    require(not args.output.exists() and not tmp.exists(),'Choose a new export destination')
    with ExitStack() as stack:
        ds=stack.enter_context(Dataset(tmp,'w',format='NETCDF4'))
        sources=[stack.enter_context(Dataset(nc_path('train_'+s))) for s in heat.sources]
        metadata(ds,dates,lat[rows],lon[cols],sources[0],args.member,args.weights)
        if args.calendar_only:
            ds.title='ClimX calendar-only daily realization'
            ds.temperature_schedule_sha256=ds.rain_schedule_sha256=digest(args.weights/'calendar_plan.npz')
        for j,year in enumerate(years):
            n=int(counts[year])
            out=slice(j*DAYS,j*DAYS+n)
            scenario,donor=divmod(int(heat.analogs[args.member,year]),85)
            for k in OTHER:
                field=daily_variable(sources[scenario],k)
                a=field[0,donor*DAYS:donor*DAYS+n,rows,cols]
                require(np.isfinite(a).all(),f'Nonfinite {k}')
                ds[k][out,:,:]=a
        for j,tile in enumerate(tiles):
            dest=slice(j*TILE_HEIGHT,(j+1)*TILE_HEIGHT)
            for variables,plan in [(TEMPERATURE,heat),(('pr',),rain)]:
                inputs=read_tile(plan.sources,variables,tile)
                response=fit_response(inputs,plan.source_warming) if variables==TEMPERATURE else {}
                for t,year in enumerate(years):
                    n=int(counts[year])
                    out=slice(t*DAYS,t*DAYS+n)
                    fields=predict_daily(inputs,response,plan,np.array([args.member]),year,slice(0,n))
                    for k,x in fields.items():
                        slab=x[0].reshape(n,TILE_HEIGHT,GRID[1])[:,:,cols]
                        require(np.isfinite(slab).all(),f'Nonfinite {k}')
                        ds[k][out,dest,:]=slab
                del inputs
            print('Exported strip',tile,flush=True)
    tmp.replace(args.output)
    print(args.output, 'days',len(dates),'fields',len(TARGET_VARIABLES),flush=True)

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=WEIGHTS)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--member',type=int,required=True)
    p.add_argument('--calendar-only',action='store_true',help='Use the aligned original weather donors.')
    p.add_argument('--first',type=int,default=2015)
    p.add_argument('--last',type=int,default=2100)
    p.add_argument('--tile',type=int,help='Optional four-row latitude strip, indexed 0 to 47')
    p.add_argument('--lon',type=int,nargs=2,default=(0,GRID[1]),help='Longitude start and exclusive stop')
    export(p.parse_args())

if __name__=='__main__':
    run()
