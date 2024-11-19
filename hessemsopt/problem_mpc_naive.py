#!/usr/bin/env python3

from hessemssim import controllers as con

from hessemsopt.problem import OptProblemConfig


class MPCNaiveOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a MPCBasedController
    simulation."""
    # Which controller shall be used
    _controller = con.MPCController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        raise NotImplementedError
