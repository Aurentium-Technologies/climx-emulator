"""Local controls using synthetic draws and the supplied fitted plans."""
from dataclasses import replace
from datetime import timedelta
import unittest
from pathlib import Path

import cftime
import numpy as np
import xarray as xr

from annual import official_indices, quantiles_across_members
from fit import pair,load_plans
from inputs import check_calendar
from verify import COLUMNS,LEVELS,N,validate_fields

class CalendarTests(unittest.TestCase):
    def test_calendar(self):
        start=cftime.DatetimeNoLeap(2015,1,1,12)
        time=[start+timedelta(days=i) for i in range(31389)]
        lengths=check_calendar(time)
        self.assertEqual(lengths.tolist(),[365]*85+[364])
        with self.assertRaises(ValueError):
            check_calendar([*time,time[-1]+timedelta(days=1)])
        time[100]=time[99]
        with self.assertRaises(ValueError):
            check_calendar(time)

    def test_five_day_window(self):
        lat=np.array([30.,32.])
        lon=np.array([20.,40.])
        previous=np.full((2,4,4),10./86400,dtype='f4')
        current=np.full((2,365,4),1./86400,dtype='f4')
        y=official_indices({'pr':current},previous,365,xr.Dataset(),lat,lon,names=('Rx5day',))
        np.testing.assert_allclose(y,41.,atol=.0001)
        no_prior=official_indices({'pr':current},None,365,xr.Dataset(),lat,lon,names=('Rx5day',))
        np.testing.assert_allclose(no_prior,5.,atol=.0001)

    def test_last_year_duration(self):
        k=np.full((2,364,4),310.,dtype='f4')
        got=official_indices({'tasmax':k},None,364,xr.Dataset(),np.array([-2.,2.]),
                             np.array([25.,35.]),names=('SU',))
        self.assertTrue((got==364).all())

class EnsembleTests(unittest.TestCase):
    def test_aligned_control(self):
        from calendar_entry import original_plan
        control=original_plan()
        heat,rain=load_plans()
        np.testing.assert_array_equal(np.sort(control.analogs,axis=0),
                                      np.sort(heat.analogs,axis=0))
        self.assertTrue(np.any(control.analogs!=rain.analogs))

    def test_quantiles(self):
        x=np.random.default_rng(492).integers(0,365,size=(15,N,20)).astype('f4')
        x[0]+=365
        q=quantiles_across_members(x)
        independent=np.quantile(x.astype('f8'),LEVELS,axis=1,method='linear').swapaxes(0,1)
        np.testing.assert_allclose(q,independent,rtol=0,atol=1e-6)
        validate_fields(x.mean(1),q,364)

    def test_pairing(self):
        heat,rain=load_plans()
        # Reorder the equivalent input draws and recover the same number of pairs.
        shuffled=replace(heat,analogs=heat.analogs[::-1],daily_warming=heat.daily_warming[::-1])
        matched=pair(shuffled,rain)
        np.testing.assert_array_equal((matched.analogs==rain.analogs).sum(0),
                                      (heat.analogs==rain.analogs).sum(0))
        for t in range(86):
            before=sorted(zip(heat.analogs[:,t],heat.daily_warming[:,t]))
            after=sorted(zip(matched.analogs[:,t],matched.daily_warming[:,t]))
            self.assertEqual(before,after)

    def test_short_year_and_member_consistency(self):
        mu=np.zeros((len(COLUMNS),2),'f4')
        q=np.zeros((len(COLUMNS),len(LEVELS),2),'f4')
        mu[2]=365
        q[2]=365
        validate_fields(mu,q,365)
        with self.assertRaises(ValueError):
            validate_fields(mu,q,364)
        mu[2]=12
        q[2]=300
        with self.assertRaises(ValueError):
            validate_fields(mu,q,365)

if __name__=='__main__':
    unittest.main()
