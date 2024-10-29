#!/usr/bin/env python3

import pygmo as pg

from hessemsopt import problem
from hessemsopt.pygmowrapper import PygmoPlugin

class OptAutoConfig:
    """ - TODO Rewrite doc - Calls set_algorithm() and set_algo_config() and
    set_archi_config() with problem specific std values depending on the
    problem configuration probconf passed during __init__() (or passed
    via .set_problem_config()).

    If you write an autoconfig (._config_<controllername>()) method for a
    specific controller, call the set_* methods in the following order:
        .set_algorithm()
            # also calls .set_problem() with right options,
            # .set_algo_config() with default options and
            # .set_archi_config() with default options
        .set_algo_config(<...>)
            # optional but recommended, overwrite std .algo_config()
            # values with specific ones that best suit the controller
            # problem
        .set_problem(<...>)
            # optional, normally not needed as correctly set by
            # .set_algorithm(), specify as_constrained=True/False
        .set_archi_config(<...>)
            # optional but recommended, set in a way that best suits the
            # problem and algorithm.

    See
        https://esa.github.io/pygmo2/archipelago.html
        https://esa.github.io/pygmo2/problem.html
        https://esa.github.io/pygmo2/algorithm.html
        https://esa.github.io/pygmo2/overview.html#list-of-algorithms
    for more information.

    If you add a completely new controller or
    <Controller>OptProblemConfig with a new ._config_<controllername>
    method, make these known to the .auto_config() method via the
    known_configs and known_fcns variables within the source code of the
    method"""

    # constrained_list = [pg.gaco, pg.ihs]
    # unconstrained_list = [pg.de, pg.sade, pg.de1220, pg.gwo, pg.pso,
    #                       pg.pso_gen, pg.sea, pg.sga, pg.bee_colony,
    #                       pg.cmaes, pg.xnes]

    # ### High level functions with inputdata signature ###

    @classmethod
    def filter(cls, *args, **kwargs):
        """Specific optimiser configuration for the FilterOptProblemConfig
        (i.e. HESS with FilterController). Returns configured PygmoPlugin
        object."""
        probconf = problem.FilterOptProblemConfig(*args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def deadzone(cls, *args, **kwargs):
        """Specific optimiser configuration for the RuleBasedOptProblemConfig
        (i.e. HESS with RuleBasedController). Returns configured PygmoPlugin
        object."""
        probconf = \
            problem.DeadzoneOptProblemConfig(cls, *args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def fuzzy(cls, *args, **kwargs):
        """Specific optimiser configuration for the FuzzyOptProblemConfig
        (i.e. HESS with FuzzyController). Returns configured PygmoPlugin
        object."""
        probconf = problem.FuzzyOptProblemConfig(cls, *args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def mpc(cls, *args, **kwargs):
        """Specific optimiser configuration for the MPCOptProblemConfig
        (i.e. HESS with MPCController). Returns configured PygmoPlugin
        object."""
        probconf = problem.MPCOptProblemConfig(cls, *args, **kwargs)
        return cls.default_constrained(probconf)

    # ### High level functions with udp signature ###

    @classmethod
    def default(cls, udp):
        """Alias for .default_constrained."""
        return cls.default_constrained(udp)

    @classmethod
    def default_constrained(cls, udp):
        """Returns a configured PygmoPlugin object. It configures a user
        defined problem (argument udp) as a constrained optimisation
        problem (leaves as is) and utilizes pg.gaco as an algorithm with
        default parameters to initialize the archipelago (with default
        parameters) needed for the PygmoPlugin object."""
        problem = pg.problem(udp)
        algorithm = pg.algorithm(pg.gaco(**cls._default_gaco()))
        algorithm.set_verbosity(100)
        archipelago = pg.archipelago(prob=problem, algo=algorithm,
                                     **cls._default_archi_config())
        return PygmoPlugin(archipelago)

    @classmethod
    def default_unconstrained(cls, udp):
        """Returns a configured PygmoPlugin object. It configures a user
        defined problem (argument udp) as an unconstrained optimisation
        problem (transforms using pg.unconstrain) and utilizes pg.de as an
        algorithm with default parameters to initialize the archipelago
        (with default parameters) needed for the PygmoPlugin object."""
        problem = pg.problem(pg.unconstrain(udp, method='death penalty'))
        algorithm = pg.algorithm(uda=pg.de(**cls._default_de()))
        algorithm.set_verbosity(100)
        archipelago = pg.archipelago(prob=problem, algo=algorithm,
                                     **cls._default_archi_config())
        return PygmoPlugin(archipelago)

    # ### Mid level functions

    @classmethod
    def create_problem(cls, udp, to_unconstrained=False):
        """Creates the problem from a problem configuration. Depending on the
        argument to_unconstrained (default = False) the problem
        is constructed as a constrained optimisation problem or transformed
        into an unconstrained one."""
        if to_unconstrained:
            # transform the problem into an unconstrained one by applying
            # the unconstrained meta problem
            problem = pg.problem(pg.unconstrain(udp, method='death_penalty'))
        else:
            # create regular problem
            problem = pg.problem(udp)
        return problem

    @classmethod
    def create_algorithm(cls, uda=pg.gaco, algoconfig=None):
        if algoconfig is None:
            algoconfig = dict()
        return pg.algorithm(uda, **algoconfig)

    @classmethod
    def create_archipelago(cls, problem, algorithm=None, archiconfig=None):
        if algorithm is None:
            algorithm = cls.create_algorithm()
        if archiconfig is None:
            archiconfig = cls._default_archi_config()
        return pg.archipelago(prob=problem, algo=algorithm, **archiconfig)

    # ### Low level functions ###

    @classmethod
    def _default_gaco(cls):
        # See
        # https://esa.github.io/pygmo2/overview.html#heuristic-global-optimization
        # for a list of available algorithms and the possible configuration
        # parameters.
        return dict(seed=42, gen=1, ker=20, q=1, acc=0.05, impstop=4,
                    focus=0.5, memory=True)

    @classmethod
    def _default_de(cls):
        # See
        # https://esa.github.io/pygmo2/overview.html#heuristic-global-optimization
        # for a list of available algorithms and the possible configuration
        # parameters.
        return dict(gen=1, F=0.8, CR=0.9, variant=2, ftol=1e-6, xtol=1e-6,
                    seed=42)

    @classmethod
    def _default_archi_config(cls):
        # See
        # https://esa.github.io/pygmo2/archipelago.html
        # for a list of possible configuration parameters.
        return dict(n=2, pop_size=20, seed=42, t=pg.fully_connected())


