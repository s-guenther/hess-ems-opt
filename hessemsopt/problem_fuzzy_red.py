#!/usr/bin/env python3

import numpy as np

from hessemssim import controllers as con

from hessemsopt.problem import OptProblemConfig
from hessemsopt.util import weighted_random_value


# Monkey-Patch controller
def opt_vars_to_internal_vars(self):
    """This method will be monkey-patched into the _controller object of
    the FuzzyReducedOptProblemConfig object and translates the relative
    membership function support points into the normalized support points"""
    # Normalize support points to the range of [-1, 1] or [0, 1] respectively
    in1_vars = ["opt_in1_" + str(ii) for ii in range(1,7)]
    in2_vars = ["opt_in2_" + str(ii) for ii in range(1,7)]
    out_vars = ["opt_out_" + str(ii) for ii in range(1,7)]
    cumsum_in1 = np.cumsum(list(getattr(self, var) for var in in1_vars))
    cumsum_in2 = np.cumsum(list(getattr(self, var) for var in in2_vars))
    cumsum_out = np.cumsum(list(getattr(self, var) for var in out_vars))
    max_in1 = cumsum_in1[-1]
    max_in2 = cumsum_in2[-1]
    max_out = cumsum_out[-1]
    norm_in1 = (cumsum_in1/max_in1 - 0.5)*2
    norm_in2 = cumsum_in2/max_in2
    norm_out = (cumsum_out/max_out - 0.5)*2

    # write to membership function support points
    # ##
    # upper support points
    # for in1 (pin)
    self.in1_a_u = norm_in1[0]
    self.in1_b_u = norm_in1[1]
    self.in1_c_u = norm_in1[2]
    self.in1_d_u = norm_in1[3]
    self.in1_e_u = norm_in1[4]
    # for in2 (epeak)
    self.in2_a_u = norm_in2[0]
    self.in2_b_u = norm_in2[1]
    self.in2_c_u = norm_in2[2]
    self.in2_d_u = norm_in2[3]
    self.in2_e_u = norm_in2[4]
    # for out (pbase)
    self.out_a_u = norm_out[0]
    self.out_b_u = norm_out[1]
    self.out_c_u = norm_out[2]
    self.out_d_u = norm_out[3]
    self.out_e_u = norm_out[4]

    # left support points
    # for in1 (pin)
    self.in1_b_l = norm_in1[0]
    self.in1_c_l = norm_in1[1]
    self.in1_d_l = norm_in1[2]
    self.in1_e_l = norm_in1[3]
    # for in2 (epeak)
    self.in2_b_l = norm_in2[0]
    self.in2_c_l = norm_in2[1]
    self.in2_d_l = norm_in2[2]
    self.in2_e_l = norm_in2[3]
    # for in2 (epeak)
    self.out_b_l = norm_out[0]
    self.out_c_l = norm_out[1]
    self.out_d_l = norm_out[2]
    self.out_e_l = norm_out[3]

    # right support points
    # for in1 (pin)
    self.in1_a_r = norm_in1[1]
    self.in1_b_r = norm_in1[2]
    self.in1_c_r = norm_in1[3]
    self.in1_d_r = norm_in1[4]
    # for in2 (epeak)
    self.in2_a_r = norm_in2[1]
    self.in2_b_r = norm_in2[2]
    self.in2_c_r = norm_in2[3]
    self.in2_d_r = norm_in2[4]
    # for in2 (epeak)
    self.out_a_r = norm_out[1]
    self.out_b_r = norm_out[2]
    self.out_c_r = norm_out[3]
    self.out_d_r = norm_out[4]

class FuzzyReducedOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a FuzzyBasedController
    simulation."""
    # Which controller shall be used
    _controller = con.FuzzyController()
    # Monkey-Patch controller
    opt_var_names = ['opt_' + a + b
                     for a in ['in1', 'in2', 'out']
                     for b in ['_1', '_2', '_3', '_4', '_5', '_6']]
    for var in opt_var_names:
        setattr(_controller, var, 0.5)


    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        for var in self.opt_var_names:
            self.vars['controller-' + var] = [[1e-6, 1], mf_sample]
        self.linked['controller-epeak_max'] = (lambda e: e, 'peak-energy')
        self.linked['controller-pbase_max'] = (lambda p: p[1], 'base-power')
        self.linked['controller-pbase_min'] = (lambda p: p[0], 'base-power')
        self.linked['controller-ppeak_max'] = (lambda p: p[1], 'peak-power')
        self.linked['controller-ppeak_min'] = (lambda p: p[0], 'peak-power')
    
    def set_vars(self, varsvec):
        super().set_vars(varsvec)
        opt_vars_to_internal_vars(self.con)


# ##
# ## Population Function
# ##

def mf_sample(_, __, ___, ____):
    """Samples mostly in the mid of the interval [0,1] (i.e. 0.5) with a
    decreasing probability to the edges"""
    ranges = ([0.45, 0.55], [0.4, 0.6], [0.3, 0.7], [0.1, 0.9])
    weights = (0.5, 0.3, 0.15, 0.05)
    return weighted_random_value(ranges, weights)
