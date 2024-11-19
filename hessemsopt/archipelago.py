#!/usr/bin/env python3

import numpy as np
import pygmo as pg

from hessemsopt import problem as problemconfig
from hessemsopt.pygmowrapper import PygmoPlugin

STD_TOPOLOGY = pg.fully_connected(w=0.2)
STD_REPLACE_POLICY = pg.fair_replace(rate=0.2)
STD_SELECT_POLICY = pg.select_best(rate=1)


# ##
# ## Data on Algorithms and configurations
# ##

ALGO_STR_FCN_MAPPING = {
    'cmaes': pg.cmaes,
    'pso': pg.pso,
    'de1220': pg.de1220,
    # 'gaco': pg.gaco,
    'xnes': pg.xnes,
    'ihs': pg.ihs,
}

ALGO_STR_UNCONSTRAINED_MAPPING = {
    'cmaes': True,
    'pso': True,
    'de1220': True,
    # 'gaco': False,
    'xnes': True,
    'ihs': True,
}

ALGO_STR_CONFIG_MAPPING = {
    'cmaes': {
        'explore': {
        },
        'balanced': {
        },
        'exploit': {
        },
    },
    'pso': {
        'explore': {
        },
        'balanced': {
        },
        'exploit': {
        },
    },
    'de1220': {
        'explore': {
        },
        'balanced': {
        },
        'exploit': {
        },
    },
    # 'gaco': {
    #     'explore': {
    #     },
    #     'balanced': {
    #     },
    #     'exploit': {
    #     },
    # },
    'xnes': {
        'explore': {
        },
        'balanced': {
        },
        'exploit': {
        },
    },
    'ihs': {
        'explore': {
        },
        'balanced': {
        },
        'exploit': {
        },
    },
}

# ALGO_STR_VAR_ESTIMATE_MAPPING = {
#     'cmaes': lambda n: int(6 + 5*np.log(n)),
#     'pso': lambda n: int(min(max(5*n, 10), 70)),
#     'de1220': lambda n: int(min(max(10*n, 20), 300)),
#     # 'gaco': lambda n: int(6 + 5*np.log(n)),
#     'xnes': lambda n: int(6 + 5*np.log(n)),
#     'ihs': lambda n: int(min(max(7.5*n, 15), 250)),
# }

ALGO_STR_VAR_ESTIMATE_MAPPING = {
    'cmaes': lambda n: 10,
    'pso': lambda n: 10,
    'de1220': lambda n: 14,
    # 'gaco': lambda n: 5,
    'xnes': lambda n: 10,
    'ihs': lambda n: 10,
}


# proposal 05-20vars: cmaes, pso, sade, sa      using cmaes, pso, de1220, ihs
# proposal 20-50vars: cmaes, xnes, de1220, ihs  using cmaes, xnes, de1220, ihs
# consider sade for de1220; gaco for sa


# ##
# ## High level functions
# ##

def filter(problem_config):
    algo_list = ['cmaes', 'pso', 'de1220', 'ihs']
    explore_list = ['exploit', 'balanced', 'explore']
    islands = gen_island_array(problem_config, algo_list, explore_list)
    return gen_archipelago(islands)


# ##
# ## Mid level functions
# ##

def gen_island_array(problem_config, algo_list, explore_list):
    islands = []
    for algo_str in algo_list:
        for explore_str in explore_list:
            npop = estimate_population_size(
                algo_str, get_nvars(problem_config)
            )
            is_unconstrained = ALGO_STR_UNCONSTRAINED_MAPPING[algo_str]
            island = gen_island(
                problem_config,
                population_tuples=gen_population_tuples(problem_config, npop),
                algorithm=gen_algorithm(algo_str, explore_str),
                problem_to_unconstrained=is_unconstrained,
            )
            islands.append(island)
    return islands


# ##
# ## Low level functions
# ##

def gen_archipelago(
        islands,
        topology=STD_TOPOLOGY,
        replace_policy=STD_REPLACE_POLICY,
        select_policy=STD_SELECT_POLICY
    ):
    archi = pg.archipelago(
        t=topology,
        r_pol=replace_policy,
        s_pol=select_policy
    )
    for island in islands:
        archi.push_back(island)
    return archi


def gen_island(
        problem_config,
        population_tuples,
        algorithm,
        replace_policy=STD_REPLACE_POLICY,
        select_policy=STD_SELECT_POLICY,
        problem_to_unconstrained=False
    ):
    problem = gen_problem(problem_config, problem_to_unconstrained)
    population = pg.population(prob=problem)
    for candidate in population_tuples:
        population.push_back(candidate)
    island = pg.island(
        algo=algorithm,
        pop=population,
        r_pol=replace_policy,
        s_pol=select_policy
    )
    return island


def gen_problem(problem_config, to_unconstrained=False):
    if to_unconstrained:
        # transform the problem into an unconstrained one by applying
        # the unconstrained meta problem
        problem = pg.problem(
            pg.unconstrain(
                problem_config, method='death penalty'
            )
        )
    else:
        # create regular problem
        problem = pg.problem(problem_config)
    return problem


def gen_algorithm(algo_str, explore_str='balanced'):
    uda = ALGO_STR_FCN_MAPPING[algo_str]
    algo_config = ALGO_STR_CONFIG_MAPPING[algo_str][explore_str]
    return pg.algorithm(uda(**algo_config))


def gen_population_tuples(problem_config, n=None):
    return [problem_config.sample_candidate() for _ in range(n)]


def estimate_population_size(algo_str, nvars):
    est_fcn = ALGO_STR_VAR_ESTIMATE_MAPPING[algo_str]
    return est_fcn(nvars)


def get_nvars(problem_config):
    return len(problem_config.vars)

# ##
# ## Low level functions
# ##
    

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
        probconf = problemconfig.FilterOptProblemConfig(*args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def deadzone(cls, *args, **kwargs):
        """Specific optimiser configuration for the RuleBasedOptProblemConfig
        (i.e. HESS with RuleBasedController). Returns configured PygmoPlugin
        object."""
        probconf = \
            problemconfig.DeadzoneOptProblemConfig(cls, *args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def fuzzy(cls, *args, **kwargs):
        """Specific optimiser configuration for the FuzzyOptProblemConfig
        (i.e. HESS with FuzzyController). Returns configured PygmoPlugin
        object."""
        probconf = problemconfig.FuzzyOptProblemConfig(cls, *args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def mpc(cls, *args, **kwargs):
        """Specific optimiser configuration for the MPCOptProblemConfig
        (i.e. HESS with MPCController). Returns configured PygmoPlugin
        object."""
        probconf = problemconfig.MPCOptProblemConfig(cls, *args, **kwargs)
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


