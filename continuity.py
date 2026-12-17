"""Check selected columns over all dates and members without any annual caching."""
import argparse
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from annual import REFERENCE_INDICES, UNITS
from fit import load_plans, WEIGHTS
from inputs import TILE_HEIGHT, GRID, INDEX_VARS, check_calendar
from model import TEMPERATURE, configuration, fit_response, read_reference, read_tile, predict_daily
from official import indices_xclim
from verify import N, COLUMNS, FILES, LEVELS, SIZE, require

def read_selected(filename, cells):
    with pq.ParquetFile(filename) as file:
        maps=[]
        for t in range(86):
            selected=file.read_row_group(t,use_threads=False).take(cells)
            np.testing.assert_array_equal(selected.column(0).to_numpy(),t*SIZE+cells)
            maps.append(np.array([c.to_numpy() for c in selected.columns[1:]]))
        return np.stack(maps,axis=1)

def check(folder, tile, col, weights):
    lat,lon,dates=configuration()
    counts=check_calendar(dates)
    h=TILE_HEIGHT
    cells=(np.arange(h)+h*tile)*GRID[1]+col
    pos=cells%(GRID[1]*h)
    history=read_reference(tile,lat,lon).isel(lon=[col])
    indices_xclim._PERCENTILE_CACHE.clear()
    fields={}
    for p,keys in zip(load_plans(weights),[TEMPERATURE,('pr',)]):
        raw=read_tile(p.sources,keys,tile)
        response=fit_response(raw,p.source_warming) if keys==TEMPERATURE else {}
        response={k:v[:,pos] for k,v in response.items()}
        data={k:v[:,:,pos] for k,v in raw.items()}
        del raw
        for key in keys:
            fields[key]=np.empty((N,len(dates),h,1),'f4')
        for t,n in enumerate(counts):
            daily=predict_daily(data,response,p,np.arange(N),t,slice(0,n))
            for key in keys:
                fields[key][:,t*365:t*365+n,:,0]=daily[key]
    require(all(np.isfinite(v).all() for v in fields.values()),'Nonfinite daily output')
    require(np.all(fields['tasmin']<=fields['tas']) and np.all(fields['tas']<=fields['tasmax']),
            'Temperature fields out of order')
    require(np.all(fields['pr']>=0),'Negative rain')
    ds=xr.Dataset({k:(('member','time','lat','lon'),fields[k],{'units':UNITS[k]}) for k in INDEX_VARS},
                  coords={'time':dates,'lat':history.lat,'lon':history.lon})
    average=read_selected(folder/FILES['main'],cells)
    quantiles=read_selected(folder/FILES['uq'],cells).reshape(15,9,86,h)
    result=dict(days=len(dates),members=N,years=86,latitude_indices=list(range(tile*h,tile*h+h)),
                longitude_index=col,main_max_abs={},uq_max_abs={})
    for i,k in enumerate(COLUMNS):
        kwargs={'historical_data_path':history} if k in REFERENCE_INDICES else {}
        raw=indices_xclim.SELECTED_INDICES[k](ds,**kwargs)
        if k in ('TXx','TNn','Rx5day'):
            g=raw.groupby('time.year')
            a=g.min('time') if k=='TNn' else g.max('time')
            x=a.transpose('member','year','lat','lon').values[...,0]
        else:
            x=raw.transpose('member','time','lat','lon').values[...,0]
        require(x.shape==(N,86,h) and np.isfinite(x).all(),f'Invalid annual output {k}')
        mu=x.mean(0,dtype='f8')
        q=np.quantile(x.astype('f8'),LEVELS,axis=0,method='linear')
        result['main_max_abs'][k]=float(abs(mu-average[i]).max())
        result['uq_max_abs'][k]=float(abs(q-quantiles[i]).max())
        print(k,result['main_max_abs'][k],result['uq_max_abs'][k],flush=True)
        # A rolling float32 precipitation accumulation can round differently
        # when restarted each year. Count/duration comparisons are exact.
        tol=1.e-3 if k=='Rx5day' else 2.e-4 if k in ('TXx','TNn','SDII','R95p') else 0.
        np.testing.assert_allclose(mu,average[i],atol=tol,rtol=0)
        np.testing.assert_allclose(q,quantiles[i],atol=tol,rtol=0)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--tile',type=int,default=34,choices=range(48))
    p.add_argument('--column',type=int,default=218)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--weights',type=Path,default=WEIGHTS)
    a=p.parse_args()
    require(0<=a.column<GRID[1],'Invalid longitude index')
    report=check(a.folder,a.tile,a.column,a.weights)
    a.report.write_text(json.dumps(report,indent=2)+'\n')
