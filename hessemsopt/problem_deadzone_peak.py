#!/usr/bin/env python3

from hessemssim import controllers as con

from hessemsopt.problem import OptProblemConfig
from hessemsopt.problem import min_stor_dim
from hessemsopt.util import weighted_random_value
import hessemsopt.problem_deadzone_base as dzb


class DeadzonePeakOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a
    DeadzoneBasedController (peak prioritized) simulation."""
    # Which controller shall be used
    _controller = con.DeadzoneController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        self.vars["controller-slope_pos"] = [[0.3, 1], dzp_slope]
        self.vars["controller-slope_neg"] = [[0.3, 1], dzp_slope]

        ppeakmax = self.vars["peak-energy"][0][1]*self.pe_ratios[1]
        bounds_out_max = [x*ppeakmax for x in [0.01, 1]]
        bounds_out_min = [x*ppeakmax for x in [-1, -0.01]]
        self.vars["controller-out_max"] = [bounds_out_max, dzp_out_max]
        self.vars["controller-out_min"] = [bounds_out_min, dzp_out_min]
        
        # Threshold is 0 for peak-prioritized variant. Therefore, it is simply
        # written to the controller object, instead of defined as a variable
        self.con.threshold_pos = 0
        self.con.threshold_neg = 0

        bounds_window = self.vars["peak-energy"][0]
        self.vars["controller-window_up"] = [bounds_window, dzp_window_up]
        self.vars["controller-window_low"] = [bounds_window, dzp_window_low]
        self.vars["controller-gain"] = [[0, 100], dzp_gain]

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

def dzp_slope(_, __, ___, ____):
    """Slope of the deadzone function. It is expected that most of  the times
    the slope will be equal or close to 1. The ranges and weights for the
    distribution are set accordingly."""
    return dzb.dzb_slope(_, __, ___, ____)


def dzp_out_max(_, inputdata, bstor, pstor):
    """The maximum output of the deadzone function. It will be close to the
    power of the peak storage and the weights and ranges of  the weighted
    random value function are set accordingly"""
    _, epeak = min_stor_dim(inputdata, bstor, pstor)
    ppeak = epeak*pstor.specific_power
    ranges = (
        [0.95*ppeak, 1.05*ppeak],
        [0.8*ppeak, 1.1*ppeak],
        [0.5*ppeak, 0.8*ppeak]
    )
    weights = (0.55, 0.3, 0.15)
    return weighted_random_value(ranges, weights)


def dzp_out_min(_, inputdata, bstor, pstor):
    """The minimum output of the deadzone function. It will be close to the
    power of the peak storage and the weights and ranges of  the weighted
    random value function are set accordingly"""
    return -dzp_out_max(_, inputdata, bstor, pstor)


def dzp_window_up(_, inputdata, bstor, pstor):
    """Upper window reference value of the energy feedback loop. Initialized in
    the region of half the energy of the peak storage."""
    return dzb.dzb_window_up(_, inputdata, bstor, pstor)


def dzp_window_low(_, inputdata, bstor, pstor):
    """Lower window reference value of the energy feedback loop. Initialized in
    the region of half the energy of the peak storage."""
    return dzb.dzb_window_low(_, inputdata, bstor, pstor)


def dzp_gain(_, __, ___, ____):
    """Gain of the closed-loop SoE feedback"""
    return dzb.dzb_gain(_, __, ___, ____)
