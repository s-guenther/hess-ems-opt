#!/usr/bin/env python3

import numpy as np

from hessemssim import controllers as con

from hessemsopt.problem import OptProblemConfig
from hessemsopt.problem import min_stor_dim
from hessemsopt.util import weighted_random_value


class DeadzoneBaseOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a
    DeadzoneBasedController (based priorizized) simulation."""
    # Which controller shall be used
    _controller = con.DeadzoneController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        self.vars["controller-slope_pos"] = [[0.3, 1], dzb_slope]
        self.vars["controller-slope_neg"] = [[0.3, 1], dzb_slope]

        # OutMax is unbounded for base-priorized variant, Therefore, it is
        # simply written to the controller object, instead of defined as a
        # variable. Instead of setting it to inf, it is set to the maximum
        # value of the input time series 
        self.con.out_max = np.max(self.data.val)
        self.con.out_min = np.min(self.data.val)
        
        pbasemax = self.vars["base-energy"][0][1]*self.pe_ratios[0]
        bounds_t_pos = [x*pbasemax for x in [0.01, 1]]
        bounds_t_neg = [x*pbasemax for x in [-1, -0.01]]
        self.vars["controller-threshold_pos"] = [bounds_t_pos, dzb_thresh_pos]
        self.vars["controller-threshold_neg"] = [bounds_t_neg, dzb_thresh_neg]

        bounds_window = self.vars["peak-energy"][0]
        self.vars["controller-window_up"] = [bounds_window, dzb_window_up]
        self.vars["controller-window_low"] = [bounds_window, dzb_window_low]
        self.vars["controller-gain"] = [[0, 100], dzb_gain]

        self.linked["controller-base_max"] = (lambda p: p[1], "base-power")
        self.linked["controller-base_min"] = (lambda p: p[0], "base-power")
        self.linked["controller-peak_max"] = (lambda p: p[1], "peak-power")
        self.linked["controller-peak_min"] = (lambda p: p[0], "peak-power")

    def _update_linked(self):
        """Overwrite parent class method, to additionally sanity check and
        reconfigure set variables. Specifically:
        The optimization is free to set
            `controller-window_up` < `controller-window_low`
        which is not reasonable and can lead to unexpected EMS behaviour.
        Therefore, the `window_up` value and `window_low` value are swapped in
        this case to mitigate the issue.
        Be aware that this introduces a fitness plateau/neutral landscape,
        which slightly degenerates the optimization problem, but this is
        accepted."""
        super()._update_linked()
        if "controller-window_up" in self.vars:
            w_up = self._getattr_via_str('controller-window_up')
            w_low = self._getattr_via_str('controller-window_low')
            if w_up < w_low:
                self._setattr_via_str('controller-window_low', w_up)
                self._setattr_via_str('controller-window_up', w_low)


# ##
# ## Population functions
# ##

def dzb_slope(_, __, ___, ____):
    """Slope of the deadzone function. It is expected that most of  the times
    the slope will be equal or close to 1. The ranges and weights for the
    distribution are set accordingly."""
    ranges = ([1, 1], [0.9, 1.0], [0.8, 1])
    weights = (0.75, 0.15, 0.1)
    return weighted_random_value(ranges, weights)


def dzb_thresh_pos(_, inputdata, bstor, pstor):
    """The positive threshold value of the deadzone function. It will be close
    to the power of the base storage and the weights and ranges of  the
    weighted random value function are set accordingly"""
    ebase, _ = min_stor_dim(inputdata, bstor, pstor)
    pbase = ebase*pstor.specific_power
    ranges = (
        [0.95*pbase, 1.05*pbase],
        [0.8*pbase, 1.1*pbase],
        [0.5*pbase, 0.8*pbase]
    )
    weights = (0.55, 0.3, 0.15)
    return weighted_random_value(ranges, weights)


def dzb_thresh_neg(_, inputdata, bstor, pstor):
    """The negative threshold value of the deadzone function. It will be close
    to the power of the base storage and the weights and ranges of  the
    weighted random value function are set accordingly"""
    return -dzb_thresh_pos(_, inputdata, bstor, pstor)


def dzb_window_up(_, inputdata, bstor, pstor):
    """Upper window reference value of the energy feedback loop. Initialized in
    the region of half the energy of the peak storage."""
    _, epeak = min_stor_dim(inputdata, bstor, pstor)
    ranges = (
        [0.5*epeak, 0.55*epeak],
        [0.55*epeak, 0.6*epeak],
        [0.6*epeak, 0.7*epeak]
    )
    weights = (0.5, 0.3, 0.2)
    return weighted_random_value(ranges, weights)


def dzb_window_low(_, inputdata, bstor, pstor):
    """Lower window reference value of the energy feedback loop. Initialized in
    the region of half the energy of the peak storage."""
    _, epeak = min_stor_dim(inputdata, bstor, pstor)
    ranges = (
        [0.45*epeak, 0.5*epeak],
        [0.4*epeak, 0.45*epeak],
        [0.3*epeak, 0.4*epeak]
    )
    weights = (0.5, 0.3, 0.2)
    return weighted_random_value(ranges, weights)


def dzb_gain(_, __, ___, ____):
    """Gain of the closed-loop SoE feedback"""
    ranges = ((1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1))
    weights = (0.1, 0.2, 0.6, 0.1)
    return weighted_random_value(ranges, weights)
