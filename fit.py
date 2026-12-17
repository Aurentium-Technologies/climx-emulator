"""Deterministic training and refit checks for the two-track weather generator."""
from collections import defaultdict, deque
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json

import numpy as np
from inputs import SCENARIOS,TEST,ROOT,GRID,check_stage,check_calendar
from model import AnalogPlan,configuration,fit_forcing,forcing_matrix,make_plan
from verify import N,digest,require

WEIGHTS=ROOT/'weights'
PLANS=('analog_plan.npz','rain_plan.npz')
SETTINGS={'heat':dict(physical=0.,width=.45,year_width=22.,members=N),
          'rain':dict(physical=0.,width=.90,year_width=36.,members=N)}

def pair(heat,rain):
    """Preserve all rain sequences. Match temperature years to rain years when possible."""
    require(heat.sources==rain.sources and heat.target==rain.target,'Different training sources')
    permutation=np.empty_like(heat.analogs,dtype=int)
    for year,(x,y) in enumerate(zip(heat.analogs.T,rain.analogs.T)):
        available=defaultdict(deque)
        for i,donor in enumerate(x):
            available[donor].append(i)
        unpaired=[]
        for j,donor in enumerate(y):
            if available[donor]:
                permutation[j,year]=available[donor].popleft()
            else:
                unpaired.append(j)
        left=[i for queue in available.values() for i in queue]
        left.sort(key=lambda i:(x[i]%85,x[i]//85,i))
        unpaired.sort(key=lambda i:(y[i]%85,y[i]//85,i))
        permutation[unpaired,year]=left
        np.testing.assert_array_equal(np.sort(permutation[:,year]),np.arange(N))
        best=np.minimum(np.bincount(x,minlength=255),np.bincount(y,minlength=255)).sum()
        require(np.count_nonzero(x[permutation[:,year]]==y)==best,'Incomplete matching')
    def reorder(array):
        return np.take_along_axis(array,permutation,axis=0)
    coupled=replace(heat,analogs=reorder(heat.analogs),daily_warming=reorder(heat.daily_warming))
    inv=np.argsort(permutation,axis=0)
    for key in ('analogs','daily_warming'):
        np.testing.assert_array_equal(np.take_along_axis(getattr(coupled,key),inv,axis=0),getattr(heat,key))
    return coupled

def load_plans(folder=WEIGHTS):
    metadata=json.loads((folder/'model.json').read_text())
    require(metadata['options']==SETTINGS and metadata['test']==TEST and metadata['members']==N and
            tuple(metadata['training_scenarios'])==SCENARIOS and tuple(metadata['grid'])==GRID,
            'Incorrect forecast configuration')
    plans=[]
    for f in PLANS:
        path=folder/f
        require(digest(path)==metadata['plan_sha256'][f],f'Weights checksum mismatch {f}')
        with np.load(path,allow_pickle=False) as z:
            p=AnalogPlan(tuple(z['sources'].tolist()),str(z['target'].item()),z['source_warming'],
                         z['target_warming'],z['analogs'],float(z['scale_temperature']),
                         float(z['scale_precipitation']),z['daily_warming'])
        require(p.sources==SCENARIOS and p.target==TEST and p.scale_temperature==1.0 and
                p.scale_precipitation==0.0, 'Unexpected generator')
        require(p.analogs.shape==(N,86) and p.analogs.dtype.kind in 'iu' and p.analogs.min()>=0
                and p.analogs.max()<255,'Unexpected donor schedule')
        for field,shape in [(p.daily_warming,(N,86)),(p.source_warming,(255,)),(p.target_warming,(86,))]:
            require(field.shape==shape and np.isfinite(field).all(),'Invalid temperature series')
        plans.append(p)
    return tuple(plans)

def train():
    check_stage()
    check_calendar(configuration()[2])
    driver,beta=fit_forcing(SCENARIOS,forcing_matrix(),adjust_common_response=True,ridge=.001)
    heat,rain=[make_plan(SCENARIOS,TEST,driver,N,opt['width'],opt['year_width'],1.,0.,.30)
               for opt in SETTINGS.values()]
    coupled=pair(heat,rain)
    details=dict(training_scenarios=SCENARIOS,test=TEST,members=N,grid=GRID,options=SETTINGS,
                 forcing_coefficients=beta.tolist(),ridge=.001,gas_response_years=[2,12,50],
                 state_spacing=.30,shared_before=float(np.mean(heat.analogs==rain.analogs)),
                 shared_after=float(np.mean(coupled.analogs==rain.analogs)),
                 final_date='2100-12-30',realization_weights='equal')
    return (coupled,rain),details

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Write fresh fitted plans to a new directory.')
    parser.add_argument('--expected',type=Path,default=WEIGHTS,help='Supplied model directory.')
    parser.add_argument('--fresh',action='store_true',help='Train without reading the supplied weights.')
    args=parser.parse_args()
    if args.fresh and not args.output:
        parser.error('--fresh requires --output')
    plans,details=train()
    if not args.fresh:
        original=load_plans(args.expected)
        for refitted,saved in zip(plans,original):
            for key,values in vars(refitted).items():
                if np.asarray(values).dtype.kind=='f':
                    np.testing.assert_allclose(values,getattr(saved,key),rtol=0,atol=1e-10)
                else:
                    np.testing.assert_array_equal(values,getattr(saved,key))
        details['matched_saved_plans']=True
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
        for p,name in zip(plans,PLANS):
            np.savez(args.output/name,**asdict(p))
        details['plan_sha256']={k:digest(args.output/k) for k in PLANS}
        (args.output/'model.json').write_text(json.dumps(details,indent=2)+'\n')
        load_plans(args.output)
    print(json.dumps(details,indent=2))

if __name__=='__main__':
    run()
