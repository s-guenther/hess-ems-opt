#!/usr/bin/env python3

from copy import deepcopy

import numpy as np
import pygmo as pg


class PygmoPlugin:
    def __init__(self, archipelago):
        """The PygmoPlugin is responsible for managing the optimisation of a
        HESS-Controller problem.
        It accepts an archipelago as input which contains the problem and 
        its configuration as well as an algorithm and corresponding 
        parameters to solve the problem.
        The class is intendet to be called by OptAutoConfig. See help of 
        this class for more information.
        
        The class mainly acts as an adapter to the pygmo framework and 
        provides methods to command and query this framework.
        
        The PygmoPlugin uses the archipelago paradigm of pygmo.
        See
            https://esa.github.io/pygmo2/index.html
            https://esa.github.io/pygmo2/archipelago.html
            https://esa.github.io/pygmo2/algorithm.html
            https://esa.github.io/pygmo2/overview.html#list-of-algorithms
        and also
            https://esa.github.io/pagmo2/index.html
        for more information."""

        # declare object properties
        self.archi = archipelago

    def solve(self, n_evolve=1, *, wait=False):
        """Applies the specified optimisation algorithm with specified
        preferences to the specified optimisation problem.
        Starts a separate thread, i.e. the method returns immediately and the
        optimisation runs in the background. You can check the status with
        .get_solve_status() or you can pass as argument to solve wait=True."""
        self.archi.evolve(n_evolve)
        if wait:
            self.archi.wait()

    def evolve(self, *args, **kwargs):
        """Alias for self.solve()."""
        return self.solve(*args, **kwargs)

    def get_status(self):
        """Returns 'not initialized', 'idle', 'busy', 'idle_error',
        'busy_error' depending on the state of the archipelago"""
        return str(self.archi.status).split(".")[-1]

    def get_opt_vars(self, island=None):
        """Returns best found decision vector as vector. Make sure the
        optimisation is finished before calling this method."""
        if island is None:
            island = self.best_island()
        return self.archi.get_champions_x()[island]

    def get_opt_objvals(self, island=None):
        """Return objective value and corresponding constraint values of the
        best solution found by the optimisation. Make sure the optimisation
        is finished before calling this method."""
        if island is None:
            island = self.best_island()
        return self.archi.get_champions_f()[island]

    def best_island(self):
        return int(np.argmin(self.archi.get_champions_f()))

    def get_opt_para(self, island=None):
        """Return decision vector as dict. Make sure the optimisation is
        finished before calling this method."""
        if island is None:
            island = self.best_island()
        x = self.get_opt_vars(island)
        udp = self._get_udp()
        varnames = udp.get_varnames()
        return {name: val for name, val in zip(varnames, x)}

    def get_opt_simsetup(self, island=None):
        """Returns the simulated simulation setup for the best found
        candidate solution, so you can query time series data or other
        integral results from the returned object. Make sure the optimisation
        is finished before calling this method."""
        if island is None:
            island = self.best_island()
        x = self.get_opt_vars(island)
        udp = deepcopy(self._get_udp())
        udp.set_vars(x)
        udp.simulate()
        return udp.simsetup

    def _get_udp(self, island=None):
        if island is None:
            island = self.best_island()
        island = self.archi[island]
        population = island.get_population()
        problem = population.problem
        udp = problem.extract(object)
        if not udp:
            udp = problem.extract(pg.unconstrain).inner_problem.extract(object)
        return udp
