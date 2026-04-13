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
        self.vars["controller-w2"] = [[0.001, 0.999], mpc_w2]
        self.vars["controller-normref"] = [[0, 1], mpc_ref]

        self.linked["controller-w3"] = (lambda w2: max(1 - w2, 0), "controller-w2")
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
        self.vars["controller-pred_horizon"] = [[1, 30], mpc_pred_horizon]


class MPC100FullOptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with 100 Prediction steps with full knowledge"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_horizon = 100
        self.con.use_cache = 20
        self.con._cachesize = 20
        self.con._initialize_cache()


class MPC30FullOptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with 30 Prediction steps with full knowledge"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_horizon = 30
        self.con.use_cache = 6
        self.con._cachesize = 6
        self.con._initialize_cache()


class MPC10FullOptProblemConfig(MPCGenericOptProblemConfig):
    """MPC with 10 Prediction steps with full knowledge"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.con.pred_horizon = 10
        self.con.use_cache = 2
        self.con._cachesize = 2
        self.con._initialize_cache()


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
    #weights = (0.4, 0.25, 0.2, 0.1, 0.03, 0.02)
    weights = (0.0, 0.0, 0.1, 0.4, 0.4, 0.1)
    return weighted_random_value(ranges, weights)


def mpc_ref(_, __, ___, ____):
    """Reference value of the closed-loop SoE feedback. normalized in [0, 1]""" 
    ranges = ([1, 0.8], [0.8, 0.6], [0.6, 0.4], [0.4, 0])
    weights = [0.5, 0.2, 0.2, 0.1]
    return weighted_random_value(ranges, weights)


def mpc_pred_horizon(_, __, ___, ____):
    """Predominantly smaller values in [2, 6], with occasional larger values.
    """
    ranges = ([2, 6], [6, 13], [13, 20], [20, 30])
    weights = (0.75, 0.15, 0.07, 0.03)
    return weighted_random_value(ranges, weights)
