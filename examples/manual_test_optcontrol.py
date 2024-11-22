#!/usr/bin/env python3

import time

from hessemsopt import factories
from hessemsopt import archipelago
#from hessemsopt.problem_deadzone_base import DeadzoneBaseOptProblemConfig
#from hessemsopt.problem_deadzone_peak import DeadzonePeakOptProblemConfig
from hessemsopt.problem_deadzone_combined import DeadzoneCombinedOptProblemConfig
from hessemsopt.pygmowrapper import PygmoPlugin

if __name__ == '__main__':
    # ### OptProblemConfig
    inputdata = factories.SignalFactory.defined_rand()
    optprob = DeadzoneCombinedOptProblemConfig(inputdata, pe_ratios=[1/3, 3])

    print('Get and set var setup')
    print(optprob.get_var_setup())
    varvec_filter = [200, 100, 0, 0.001, 20, -0.18]
    varvec_dzb = [1.5, 0.34, 1, 1, 1, 1, 0.5, 0.5, 1, 1, 0.1]
    varvec_dzp = [1.5, 0.34, 1, 1, 1, 1, 0.5, 0.5, 1, 1, 0.1]
    varvec_dzc = [1.5, 0.34, 1, 1, 1, 1, 0.5, 0.5, 1, 1, 0.1]
    optprob.set_vars(varvec_dzc)
    print(optprob.get_var_setup())

    print('Simulate')
    optprob.simulate()
    optprob.simsetup.plot()

    print(f'Bounds: {tuple(optprob.get_bounds())}')
    print(f'Constraints: {tuple(optprob.get_constraints())}')
    print(f'Objective Value: {optprob.get_obj()}')
    # filtprob.simsetup.plot()
    optprob.fitness(varvec_dzb)
    print(optprob.get_extra_info())

    print('\n\nSetting up archipelago')
    x=time.time()
    pgwrapper = PygmoPlugin(archipelago.filter(optprob))
    y=time.time()
    print(f'Elapsed time: {y-x}s')

    # filtopt.solve()
    print('\n\nDoing 2 solve rounds')
    x=time.time()
    pgwrapper.archi.evolve(2)
    pgwrapper.archi.wait()
    y=time.time()
    print(f'Elapsed time: {y-x}s')
    print(pgwrapper.archi)
    pgwrapper.archi.wait_check()

    dummy_breakpoint = True
