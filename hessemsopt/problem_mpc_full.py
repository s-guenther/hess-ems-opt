#!/usr/bin/env python3

from hessemssim import controllers as con

from hessemsopt.problem import OptProblemConfig
from hessemsopt.util import weighted_random_value


class MPCGenericOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a MPCBasedController
    simulation."""
    # Which controller shall be used
    _controller = con.MPCController()
    

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.input_data = self.data
        self.con.tau_base = self.base.selfdischarge
        self.con.tau_peak = self.peak.selfdischarge
        self.con.eta_base = self.base.efficiency[0]
        self.con.eta_peak = self.peak.efficiency[0]
        self.con.w1 = 1e5
        # Monkey patch controller with normref variable
        self.con.normref = 0.5

    def _set_controller_problem(self):
        self.vars["controller-w2"] = [[0, 1], mpc_w2]
        self.vars["controller-normref"] = [[0, 1], mpc_ref]

        self.linked["controller-w3"] = (lambda w2: 1 - w2, "controller-w2")
        self.linked["controller-ref"] = \
            (lambda nref, ep: nref*ep, "controller-normref", "peak-energy")

        self.linked["controller-ebase_max"] = (lambda e: e, "base-energy")
        self.linked["controller-epeak_max"] = (lambda e: e, "peak-energy")
        self.linked["controller-pbase_max"] = (lambda p: p[1], "base-power")
        self.linked["controller-pbase_min"] = (lambda p: p[0], "base-power")
        self.linked["controller-ppeak_max"] = (lambda p: p[1], "peak-power")
        self.linked["controller-ppeak_min"] = (lambda p: p[0], "peak-power")


class MPCNaiveOptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with Naive forcast, prediction horizon is a variable."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_method = 'naive'
        self.con._predict = self.con._predict_naive

    def _set_controller_problem(self):
        super()._set_controller_problem()
        self.vars["controller-pred_horizon"] = [[1, 100], mpc_pred_horizon]


class MPCFull100OptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with 100 Prediction steps with full knowledge"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_horizon = 100


class MPCFull46OptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with 46 Prediction steps with full knowledge"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_horizon = 46


class MPCFull22OptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with 22 Prediction steps with full knowledge"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_horizon = 22


class MPCFull10OptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with 10 Prediction steps with full knowledge"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_horizon = 10


# ##
# ## Population functions
# ##


def mpc_w2(_, __, ___, ____):
    """Predominantly close to 1 with a with occasional larger deviations"""
    ranges = (
        [1.0, 1.0],
        [1.0, 0.99],
        [0.99, 0.97],
        [0.97, 0.95],
        [0.95, 0.9],
        [0.9, 0.8])
    weights = (0.4, 0.25, 0.2, 0.1, 0.03, 0.02)
    return weighted_random_value(ranges, weights)


def mpc_ref(_, __, ___, ____):
    """Reference value of the closed-loop SoE feedback. normalized in [0, 1]""" 
    ranges = ([0.48, 0.52], [0.4, 0.6], [0.2, 0.8])
    weights = [0.5, 0.35, 0.15]
    return weighted_random_value(ranges, weights)


def mpc_pred_horizon(_, __, ___, ____):
    """Predominantly smaller values in [0, 20], with occasional larger values.
    """
    ranges = ([1, 20], [20, 40], [40, 60], [60, 100])
    weights = (0.75, 0.15, 0.07, 0.03)
    return weighted_random_value(ranges, weights)
