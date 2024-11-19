#!/usr/bin/env python3

import numpy as np
from scipy import fft

from hessemssim import controllers as con

from hessemsopt.problem import OptProblemConfig
from hessemsopt.problem import min_stor_dim
from hessemsopt.util import weighted_random_value, uniform


class FilterOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a FilterController
    simulation."""
    # Which controller shall be used
    _controller = con.FilterController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        # bounds empirically set, should be generous and should not restrict
        # search space
        # self.vars['controller-k'] = [0, 10]
        # self.vars['controller-fcut'] = [0, 2]
        fcut = estimate_filter_cutoff(self.data, self.base, self. peak)
        epeak_max = self.vars["peak-energy"][0][1]
        self.vars['controller-fcut'] = [[fcut/100, fcut*10], filter_fcut]
        self.vars['controller-gain'] = [[0, 1], filter_gain]
        self.vars['controller-ref'] = [[0, epeak_max], filter_ref]
        self.vars['controller-finit'] = [
            [1.5*np.min(self.data.val), 1.5*np.max(self.data.val)],
            filter_finit
        ]


# ##
# ## Population functions
# ##

def estimate_filter_cutoff(inputdata, bstor, pstor, adjust=3):
    """Helper Function - Try to determine a well suited cutoff frequency for
    the filter-based EMS depending on the power spectrum of the passed
    time series."""
    e_base, e_peak = min_stor_dim(inputdata, bstor, pstor)
    eratio = e_base/(e_base + e_peak)
    ts = inputdata.val
    f_ts = fft.fft(ts)[1:int(len(ts)/2)]
    power_spec = np.abs(f_ts)  # removed square from official power spectrum
    cum_power = np.cumsum(power_spec)
    total = cum_power[-1]
    ind = np.searchsorted(cum_power, eratio*total)
    estimate = ind/len(cum_power)*adjust
    return estimate


def filter_fcut(_, inputdata, bstor, pstor):
    """Filter cut-off frequency of the filter-based ems"""
    fcut = estimate_filter_cutoff(inputdata, bstor, pstor)
    ranges = [(fcut/(2**i), fcut*(i+1)) for i in range(5)]
    weights = [0.2]*5
    return weighted_random_value(ranges, weights)


def filter_gain(_, __, ___, ____):
    """Gain of the closed-loop SoE feedback"""
    ranges = ((1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1))
    weights = (0.1, 0.2, 0.6, 0.1)
    return weighted_random_value(ranges, weights)


def filter_ref(_, inputdata, bstor, pstor):
    """Reference value of the closed-loop SoE feedback.""" 
    _, eref = min_stor_dim(inputdata, bstor, pstor)
    ranges = [(lb*eref, ub*eref) for lb, ub in
              ([0.5, 0.5], [0.4, 0.8], [0.2, 1], [0, 1.5])]
    weights = [0.4, 0.3, 0.2, 0.1]
    return weighted_random_value(ranges, weights)


def filter_finit(_, inputdata, __, ___):
    """Initial value of the integrator of the PT1 within the filter"""
    minval = min(0, inputdata.val[0])
    maxval = max(0, inputdata.val[0])
    return uniform([minval, maxval])
