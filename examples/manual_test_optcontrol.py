#!/usr/bin/env python3

import time

from hessemsopt import factories
from hessemsopt import archipelago
from hessemsopt.problem_filter import FilterOptProblemConfig
from hessemsopt.pygmowrapper import PygmoPlugin

if __name__ == '__main__':
    # ### OptProblemConfig
    inputdata = factories.SignalFactory.defined_rand()
    filtprob = FilterOptProblemConfig(inputdata, pe_ratios=[1/3, 3])

    print('Get and set var setup')
    print(filtprob.get_var_setup())
    varvec = [200, 100, 0, 0.001, 20, -0.18]
    filtprob.set_vars(varvec)
    print(filtprob.get_var_setup())

    print('Simulate')
    filtprob.simulate()

    print(f'Bounds: {tuple(filtprob.get_bounds())}')
    print(f'Constraints: {tuple(filtprob.get_constraints())}')
    print(f'Objective Value: {filtprob.get_obj()}')
    # filtprob.simsetup.plot()
    filtprob.fitness(varvec)
    print(filtprob.get_extra_info())

    print('\n\nSetting up archipelago')
    x=time.time()
    filtopt = PygmoPlugin(archipelago.filter(filtprob))
    y=time.time()
    print(f'Elapsed time: {y-x}s')

    # filtopt.solve()
    print('\n\nDoing 2 solve rounds')
    x=time.time()
    filtopt.archi.evolve(2)
    filtopt.archi.wait()
    y=time.time()
    print(f'Elapsed time: {y-x}s')
    print(filtopt.archi)
    filtopt.archi.wait_check()

    dummy_breakpoint = True
