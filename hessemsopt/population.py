#!/usr/bin/env python3
"""
Defines functions that are responsible for generating the initial population of
a specific OptProblemConfig. They all have the same signature:

    population(
        (lower bound, upper bound),
        inputdata,
        base storage,
        peak storage,
    )

And are responsible of the population generation for one dimension of the
variable vector. I.e. each variable within the variable vector has its own
function to randomly sample the dimension.
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy import fft

from hessemssim.util import ideal_energy
from hessemssim.util import rated_power_from_signal


# ##
# ## Storage Base and Peak
# ##

def base(bounds, inputdata, bstor, pstor):
    """Calls `_storage()` with `stor_id=0`."""
    return _storage(bounds, inputdata, bstor, pstor, stor_id=0)


def peak(bounds, inputdata, bstor, pstor):
    """Calls `_storage()` with `stor_id=1`."""
    return _storage(bounds, inputdata, bstor, pstor, stor_id=1)


# ## Subroutines for the above two

# Dataframe that stores all relevant results from the loss study, to use the
# results obtained by ideal-dispatch optimization as initial values for the ems
# optimization 
_PRECOMPUTE_DF_PATH = (
    Path(__file__).parent.parent / "data" / "precompute_df.pkl"
)
_PRECOMPUTE_DF = pd.read_pickle(_PRECOMPUTE_DF_PATH)


def _storage(bounds, inputdata, bstor, pstor, stor_id):
    """There are two major hotspots - one is in the intersection of the
    pe-ratio lines, one is the dimension for one storage, some are in
    between. As an Option, use also optimum found in pre-study, by provding the
    data in a dataframe stored in the project folder, if the inputdata time
    series id matches one in the pre-study ts ids. `stor_id` can take two
    values: 0 for base storage, 1 for peak storage"""
    min_stor = _min_stor_dim(inputdata, bstor, pstor)[stor_id]
    is_ts_present = _check_ts_avail_in_db(inputdata.name)
    if is_ts_present:
        ranges = (
            (min_stor, min_stor*1.2),
            (min_stor*1.2, min_stor*1.5),
            (min_stor*1.5, bounds[1]*1.2)
        )
        weights = (0.7, 0.2, 0.1)
    else:
        ranges = (
            (min_stor, min_stor*1.3),
            (min_stor*1.3, max(bounds[1]/1.2, min_stor*1.3)),
            (bounds[1]/1.2, bounds[1])
        )
        weights = (0.5, 0.2, 0.3)
    return weighted_random_value(ranges, weights)


def _min_stor_dim(inputdata, bstor, pstor):
    """Returns the minimum (estimated) storage pair (e_base, e_peak), either by
    lookup, if the time series defined in `inputdata` is present in the
    `PRECOMPUTED_DF` or by intersection, if this is not the case (calls the
    adequate functions defined in this module)""" 
    is_ts_present = _check_ts_avail_in_db(inputdata.name)
    if is_ts_present:
        min_stor = _min_stor_dim_by_db(inputdata, bstor, pstor)
    else:
        min_stor = _min_stor_dim_by_intersect(inputdata, bstor, pstor)
    return min_stor


def _check_ts_avail_in_db(name):
    """Checks if the time series `name` in within the `PRECOMPUTE_DF`"""
    try:
        tsid = int(name.lstrip("ESTSS "))
    except ValueError:
        is_available = False
        return is_available
    is_available = tsid in _PRECOMPUTE_DF["tsid"]
    return is_available


def _min_stor_dim_by_db(inputdata, bstor, pstor):
    """Extracts the tsid from the input, searches for this id in PRECOMPUTE_DF
    and returns (energy_base, energy_peak) for the pairing that is determined
    by `bstor` and `pstor`"""
    tsid = int(inputdata.name.lstrip("ESTSS "))
    pe_base = max(abs(bstor.power))/bstor.energy
    pe_peak = max(abs(pstor.power))/pstor.energy
    pe_base_vec = [0.2, 0.4, 0.6]
    pe_peak_vec = [2, 3, 6]
    pe_base_select = _select_closest(pe_base_vec, pe_base)
    pe_peak_select = _select_closest(pe_peak_vec, pe_peak)
    pairing_str = f"{pe_base_select:.1f}-{pe_peak_select:d}"
    ebase, epeak = tuple(
        *_PRECOMPUTE_DF.query(
            f"tsid == {tsid} & pairing == {pairing_str}"
        )[["energy_b", "energy_p"]].to_numpy()
    )
    return ebase, epeak

def _select_closest(v, x):
    """selects the element in `v` that is closest to `x`"""
    return v[np.argmin(np.abs(v - x))]


def _min_stor_dim_by_intersect(inputdata, bstor, pstor):
    """Takes the P/E ratios of the storages by `bstor` and `pstor` as well as
    the pe ratio of the input by `inputdata` to calculate the energies at the
    intersection as a 2-tuple (energy_base, energy_peak) with linear
    algebra."""
    # extract pe ratios and power and energy from time series
    pe_base = np.max(np.abs(bstor.power))/bstor.energy
    pe_peak = np.max(np.abs(pstor.power))/pstor.energy
    e_ts = ideal_energy(inputdata.val)
    p_ts = np.max(np.abs(rated_power_from_signal(inputdata.val)))
    # make linear system and solve this one to get the energies
    Amat = np.array(
        [[1, 1],
         [pe_base, pe_peak]]
    )
    bvec = np.array([e_ts, p_ts])
    ebase, epeak = np.linalg.solve(Amat, bvec)
    return ebase, epeak


# ## initial state of energy functions

def init_base(_, __, ___, ____):
    """Initial SoE of base storage. Most is scratching 1, with some in
    [0.95, 1] and less in [0.95, 0.8]"""
    ranges = [(0.98, 1), (0.95, 0.98), (0.8, 0.95)]
    weights = [0.7, 0.25, 0.05]
    return weighted_random_value(ranges, weights)


def init_peak(_, __, ___, ____):
    """Initial SoE of peak storage. Most is scratching 1, with some in
    [0.9, 0.95] and less in [0.6, 0.9] """
    ranges = [(0.95, 1), (0.90, 0.95), (0.6, 0.90)]
    weights = [0.7, 0.25, 0.05]
    return weighted_random_value(ranges, weights)


# ##
# ## Filter Controller
# ##

def estimate_filter_cutoff(inputdata, bstor, pstor, adjust=3):
    """Helper Function - Try to determine a well suited cutoff frequency for
    the filter-based EMS depending on the power spectrum of the passed
    time series."""
    e_base, e_peak = _min_stor_dim(inputdata, bstor, pstor)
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
    _, eref = _min_stor_dim(inputdata, bstor, pstor)
    ranges = [(lb*eref, ub*eref) for lb, ub in
              ([0.5, 0.5], [0.4, 0.8], [0.2, 1], [0, 1.5])]
    weights = [0.4, 0.3, 0.2, 0.1]
    return weighted_random_value(ranges, weights)


def filter_finit(_, inputdata, __, ___):
    """Initial value of the integrator of the PT1 within the filter"""
    minval = min(0, inputdata.val[0])
    maxval = max(0, inputdata.val[0])
    return uniform([minval, maxval])


# ##
# ## Generalized generators
# ##

def uniform(bounds):
    return np.random.uniform(*bounds)


def weighted_random_value(
    ranges=((0.95, 1), (0.8, 0.95), (0.5, 0.8)),
    weights=(0.8, 0.1, 0.1)
    ):
    selected_range = random.choices(ranges, weights=weights, k=1)[0]
    return uniform(selected_range)
