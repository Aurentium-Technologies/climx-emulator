"""Assemble and read back both Parquet files from a complete 48-strip run."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from inputs import GRID, ROOT, STRIPS, TILE_HEIGHT
from verify import (COLUMNS, UQ_COLUMNS, FILES, SIZE, N, YEARS,
                    schema, block, digest, require, verify)

def check_run(folder):
    run=json.loads((folder/'run.json').read_text())
    required={f'strip-{i:02d}.npz' for i in range(STRIPS)}
    require(set(run['strips'])==required,'Incomplete forecast. Expected all 48 strips.')
    require(run['members']==N and run['days']==[365]*85+[364],'Incompatible model or dates')
    for path,value in run['source'].items():
        require(digest(ROOT/path)==value,f'Change in code since inference {path}')
    for name,record in run['strips'].items():
        require(digest(folder/name)==record['sha256'],f'Change in strip {name}')
    return run

def assemble_one(work, out, key, labels, source):
    n=len(labels)
    maps=np.empty((n,YEARS,*GRID),'f4')
    for j in range(STRIPS):
        with np.load(work/f'strip-{j:02d}.npz',allow_pickle=False) as f:
            data=f[source].reshape(n,YEARS,TILE_HEIGHT,GRID[1])
            require(np.isfinite(data).all(),f'Nonfinite data in strip {j}')
            maps[:,:,j*TILE_HEIGHT:(j+1)*TILE_HEIGHT]=data
    maps=maps.reshape(n,YEARS,SIZE)
    path=out/FILES[key]
    tmp=path.with_suffix('.pending')
    layout=schema(labels)
    with pq.ParquetWriter(tmp,layout,compression='zstd') as writer:
        for year in range(YEARS):
            columns=[pa.array(np.arange(year*SIZE,(year+1)*SIZE,dtype='i8'))]
            columns.extend(pa.array(x) for x in maps[:,year])
            writer.write_table(pa.Table.from_arrays(columns,schema=layout))
    with pq.ParquetFile(tmp) as f:
        require(f.schema_arrow==layout and f.metadata.num_rows==SIZE*YEARS,
                'Incorrect stored file shape')
        for year in range(YEARS):
            np.testing.assert_array_equal(block(f,year),maps[:,year])
    tmp.replace(path)
    print(f'Written and verified {path.name}',flush=True)

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strips',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='New output directory')
    args=parser.parse_args()
    check_run(args.strips)
    args.output.mkdir(parents=True,exist_ok=False)
    assemble_one(args.strips,args.output,'main',COLUMNS,'mean')
    assemble_one(args.strips,args.output,'uq',UQ_COLUMNS,'quantiles')
    result=verify(args.output)
    (args.output/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    run()
