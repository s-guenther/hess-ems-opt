#!/usr/bin/env python3

from copy import deepcopy
import multiprocess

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
    'nlopt': pg.nlopt,
    'scipy': pg.scipy_optimize,
}

ALGO_STR_UNCONSTRAINED_MAPPING = {
    'cmaes': True,
    'pso': True,
    'de1220': True,
    # 'gaco': False,
    'xnes': True,
    'ihs': True,
    'sbplx': True,
    'bobyla': True,
    'bobyqa': True,
    'nlopt': True,
    'scipy': True,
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
    'nlopt': {
        'explore': {
            'solver': 'cobyla',
        },
        'balanced': {
            'solver': 'bobyqa',
        },
        'exploit': {
            'solver': 'sbplx',
        },
    },
    'scipy': {
        'explore': {
            'method': 'COBYLA',
        },
        'balanced': {
            'method': 'Nelder-Mead',
        },
        'exploit': {
            'method': 'Nelder-Mead',
        },
    },
}

# ALGO_STR_VAR_ESTIMATE_MAPPING = {
#     'cmaes': lambda n: int(6 + 5*np.log(n)),
#     'pso': lambda n: int(min(max(5*n, 10), 70)*0.5),
#     'de1220': lambda n: int(min(max(10*n, 20), 300)*0.5),
#     # 'gaco': lambda n: int(6 + 5*np.log(n)),
#     'xnes': lambda n: int(6 + 5*np.log(n)),
#     'ihs': lambda n: int(min(max(7.5*n, 15), 250)*0.5),
# }

ALGO_STR_VAR_ESTIMATE_MAPPING = {
    'cmaes': lambda n: 10,
    'pso': lambda n: 10,
    'de1220': lambda n: 14,
    # 'gaco': lambda n: 5,
    'xnes': lambda n: 10,
    'ihs': lambda n: 10,
    'nlopt':lambda n: 1,
    'scipy':lambda n: 1,
}


# proposal 05-20vars: cmaes, pso, sade, sa      using cmaes, pso, de1220, ihs
# proposal 20-50vars: cmaes, xnes, de1220, ihs  using cmaes, xnes, de1220, ihs
# consider sade for de1220; gaco for sa

# ##
# ## High level functions
# ##

def cmaes_pso_de_ihs(
    problem_config,
    pop_lists,
    algo_list=("cmaes", "pso", "de1220")
):
    return compact_archi_gen(problem_config, pop_lists, algo_list)


def cmaes_de(problem_config, pop_lists, algo_list=("cmaes", "de1220")):
    return compact_archi_gen(problem_config, pop_lists, algo_list)


def compact_archi_gen(
    problem_config, pop_lists, algo_list=("cmaes", "de1220")
):
    islands = []
    # TODO FIXME below line overwrites passed variable/argument, renering it
    #  useless
    algo_list = ["cmaes", "pso", "de1220", "ihs"]
    for plist, algo in zip(pop_lists, algo_list):
        island = gen_island(
            deepcopy(problem_config),
            plist,
            algorithm=gen_algorithm(algo),
            problem_to_unconstrained=False,
        )
        islands.append(island)
    return PygmoPlugin(gen_archipelago(islands))


def filter(problem_config):
    algo_list = ['cmaes', 'de1220']
    # algo_list = ['cmaes', 'pso', 'de1220', 'ihs']
    # algo_list = ['cmaes', 'pso']
    explore_list = ['exploit']
    islands = gen_island_array(problem_config, algo_list, explore_list)
    return gen_archipelago(islands)


def fuzzy_red(problem_config):
    algo_list = ['cmaes', 'pso', 'de1220', 'ihs']
    explore_list = ['exploit', 'balanced', 'explore']
    islands = gen_island_array(problem_config, algo_list, explore_list)
    return gen_archipelago(islands)


def mpc(problem_config):
    algo_list = ['cmaes', 'pso', 'de1220', 'ihs']
    explore_list = ['exploit']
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
            # is_unconstrained = ALGO_STR_UNCONSTRAINED_MAPPING[algo_str]
            is_unconstrained = False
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
        population.push_back(*candidate)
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
    uda_fcn = ALGO_STR_FCN_MAPPING[algo_str]
    algo_config = ALGO_STR_CONFIG_MAPPING[algo_str][explore_str]
    uda = uda_fcn(**algo_config)
    if algo_str == 'nlopt':
        uda.maxeval = 100
    return pg.algorithm(uda)


def gen_population_tuples_future(problem_config, n, poolsize=None):
    chromosomes = [problem_config.sample_candidate() for _ in range(n)]
    pconfigs = [deepcopy(problem_config) for _ in range(len(chromosomes))]
    pool = multiprocess.Pool(poolsize)
    async_result = pool.starmap_async(
        fitness_of_chromosome,
        zip(chromosomes, pconfigs)
    )
    return async_result, chromosomes, pool


def gen_population_tuples(problem_config, n=None):
    chromosomes = [problem_config.sample_candidate() for _ in range(n)]
    pconfigs = [deepcopy(problem_config) for _ in range(len(chromosomes))]
    with multiprocess.Pool() as pool:
        f_vals = list(
            pool.starmap(
                fitness_of_chromosome,
                zip(chromosomes, pconfigs)
            )
        )
    pop_tuples = list(zip(chromosomes, f_vals))
    return pop_tuples


def fitness_of_chromosome(chromosome, problem_config):
    problem_config.set_vars(chromosome)
    problem_config.simulate()
    f = problem_config.get_obj()
    return [f]


def estimate_population_size(algo_str, nvars):
    est_fcn = ALGO_STR_VAR_ESTIMATE_MAPPING[algo_str]
    return est_fcn(nvars)


def get_nvars(problem_config):
    return len(problem_config.vars)
