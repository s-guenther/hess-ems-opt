#!/usr/bin/env python3

import numpy as np

from hessemssim import controllers as con

from hessemsopt.problem import OptProblemConfig
from hessemsopt.problem import min_stor_dim
from hessemsopt.util import weighted_random_value
import hessemsopt.problem_deadzone_base as dzb
import hessemsopt.problem_deadzone_peak as dzp


class DeadzoneCombinedOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a
    DeadzoneBasedController (combined priortization) simulation."""
    # Which controller shall be used
    _controller = con.DeadzoneController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        self.vars["controller-slope_pos"] = [[0.3, 1], dzc_slope]
        self.vars["controller-slope_neg"] = [[0.3, 1], dzc_slope]

        # In the combined prioritization, the storage acts base priorited for
        # discharging and peak-prioritized for charging. The bounds and fixed
        # constraints are taken from the adequate priorization (compare the
        # files of the other two deadzone variants)

        # Out-max is unbounded for base-prioritized in the discharging phase
        # and a variable for peak-prioritized in the charging phase.
        ppeakmax = self.vars["peak-energy"][0][1]*self.pe_ratios[1]
        bounds_out_max = [x*ppeakmax for x in [0.01, 1]]
        self.vars["controller-out_max"] = [bounds_out_max, dzc_out_max]
        self.con.out_min = np.min(self.data.val)
        
        # Threshold is 0 for peak-prioritized variant in the charging phase,
        # and a variable for base-prioritized in the discharging phase.
        self.con.threshold_pos = 0
        pbasemax = self.vars["base-energy"][0][1]*self.pe_ratios[0]
        bounds_t_neg = [x*pbasemax for x in [-1, -0.01]]
        self.vars["controller-threshold_neg"] = [bounds_t_neg, dzc_thresh_neg]
        
        bounds_window = self.vars["peak-energy"][0]
        self.vars["controller-window_up"] = [bounds_window, dzc_window_up]
        self.vars["controller-window_low"] = [bounds_window, dzc_window_low]
        self.vars["controller-gain"] = [[0, 100], dzc_gain]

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

def dzc_slope(_, __, ___, ____):
    """Slope of the deadzone function. It is expected that most of  the times
    the slope will be equal or close to 1. The ranges and weights for the
    distribution are set accordingly."""
    return dzb.dzb_slope(_, __, ___, ____)


def dzc_out_max(_, inputdata, bstor, pstor):
    """The maximum output of the deadzone function. It will be close to the
    power of the peak storage and the weights and ranges of  the weighted
    random value function are set accordingly"""
    return dzp.dzp_out_max(_, inputdata, bstor, pstor)


def dzc_thresh_neg(_, inputdata, bstor, pstor):
    """The negative threshold value of the deadzone function. It will be close
    to the power of the base storage and the weights and ranges of  the
    weighted random value function are set accordingly"""
    return dzb.dzb_thresh_neg(_, inputdata, bstor, pstor)


def dzc_window_up(_, inputdata, bstor, pstor):
    """Upper window reference value of the energy feedback loop. Initialized in
    the region of half the energy of the peak storage."""
    return dzb.dzb_window_up(_, inputdata, bstor, pstor)


def dzc_window_low(_, inputdata, bstor, pstor):
    """Lower window reference value of the energy feedback loop. Initialized in
    the region of half the energy of the peak storage."""
    return dzb.dzb_window_low(_, inputdata, bstor, pstor)


def dzc_gain(_, __, ___, ____):
    """Gain of the closed-loop SoE feedback"""
    return dzb.dzb_gain(_, __, ___, ____)
