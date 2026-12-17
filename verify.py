"""Offline, read-only checks of the two submission files. No account required."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N = 256
SHAPE = (192, 288)
SIZE = SHAPE[0] * SHAPE[1]
YEARS = 86
COLUMNS = ('TXx','TNn','SU','TR','FD','ID','WSDI','CSDI','GSL',
           'Rx5day','CDD','CWD','R95p','R10mm','SDII')
LEVELS = (.05, .1, .2, .35, .5, .65, .8, .9, .95)
UQ_COLUMNS = tuple(f'{name}_{q}' for name in COLUMNS for q in LEVELS)
DAYS = {'SU','TR','FD','ID','WSDI','CSDI','GSL','CDD','CWD','R10mm'}
FILES = {'main': 'climx-main.parquet', 'uq': 'climx-uq.parquet'}

def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def require(condition, detail):
    if not condition:
        raise ValueError(detail)

def schema(names):
    return pa.schema([('row_id',pa.int64())] + [(c,pa.float32()) for c in names])

def inspect_file(file, names):
    require(file.schema_arrow == schema(names), "Unexpected ordered columns or dtypes")
    require(file.metadata.num_rows == YEARS * SIZE, "Incomplete row set")
    require(file.num_row_groups == YEARS, "This build expects one row group per year")

def block(file, year):
    data = file.read_row_group(year, use_threads=False)
    require(data.num_rows == SIZE, "A map has the wrong size")
    require(all(c.null_count == 0 for c in data.columns), "Null prediction or ID")
    np.testing.assert_array_equal(data.column(0).to_numpy(), np.arange(year*SIZE, (year+1)*SIZE))
    values = np.stack([c.to_numpy() for c in data.columns[1:]])
    require(np.isfinite(values).all(), "Nonfinite prediction")
    return values

def validate_fields(average, quantile, days):
    require(np.all(quantile[:,1:] >= quantile[:,:-1]), "Crossing quantiles")
    require(np.all(average[0] >= average[1]) and np.all(quantile[0] >= quantile[1]),
            "Annual maximum below annual minimum")
    require(average.min() >= 0 and quantile.min() >= 0, "Negative temperatures in K, rain or counts")
    # With linear order-statistic interpolation, q(a) is between draws at
    # floor((N-1)*a) and ceil((N-1)*a). Sum resulting bounds for the sample mean.
    pos = (N-1) * np.asarray(LEVELS)
    lower_counts = np.diff(np.r_[np.ceil(pos),N])
    upper_counts = np.diff(np.r_[0,np.floor(pos)+1])
    for i,name in enumerate(COLUMNS):
        q, mu = quantile[i], average[i]
        low = np.einsum('i,ij->j',lower_counts,q,dtype='f8')/N
        require(np.all(mu >= low - 1.e-4), f"{name} mean below bound from its quantiles")
        if name in DAYS:
            require(max(q.max(),mu.max()) <= days, f"{name} exceeds {days} days")
            require(np.all(mu*N == np.rint(mu*N)), f"{name} mean inconsistent with {N} integer draws")
            require(np.all(q*4 == np.rint(q*4)), f"{name} inconsistent with linear empirical quantiles")
            high = (np.einsum('i,ij->j', upper_counts,q,dtype='f8') +
                    days*(N-upper_counts.sum()))/N
            require(np.all(mu <= high + 1.e-4), f"{name} mean above bound from its quantiles")

def verify(folder):
    paths = {k:folder/f for k,f in FILES.items()}
    info={}
    with pq.ParquetFile(paths['main']) as main, pq.ParquetFile(paths['uq']) as uq:
        inspect_file(main,COLUMNS)
        inspect_file(uq,UQ_COLUMNS)
        for year in range(YEARS):
            mu = block(main,year)
            qs = block(uq,year).reshape(len(COLUMNS),len(LEVELS),SIZE)
            validate_fields(mu,qs,364 if year==85 else 365)
        for key, file in [('main',main),('uq',uq)]:
            p = paths[key]
            info[key] = dict(file=p.name,bytes=p.stat().st_size,rows=file.metadata.num_rows,
                             columns=file.metadata.num_columns,sha256=digest(p))
    return dict(entries=info,grid=SHAPE,start=2015,end=2100,days_2100=364,members=N,
                finite=True,consecutive_ids=True,calendar_bounds=True,
                ordered_quantiles=True,mean_and_quantile_bounds=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--expected',type=Path,help="Check against a previously verified JSON report")
    args=parser.parse_args()
    result=verify(args.folder)
    if args.expected:
        expected=json.loads(args.expected.read_text())
        # JSON arrays decode as lists, including the grid dimensions.
        require(json.loads(json.dumps(result))==expected,'File signatures or validations changed')
    print(json.dumps(result,indent=2))
