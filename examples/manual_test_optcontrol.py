#!/usr/bin/env python3

from pprint import pprint
import time

from hessemsopt import factories
from hessemsopt import archipelago
#from hessemsopt.problem_deadzone_base import DeadzoneBaseOptProblemConfig
#from hessemsopt.problem_deadzone_peak import DeadzonePeakOptProblemConfig
#from hessemsopt.problem_deadzone_combined import DeadzoneCombinedOptProblemConfig
#from hessemsopt.problem_fuzzy_red import FuzzyReducedOptProblemConfig
#from hessemsopt.problem_fuzzy_full import FuzzyFullOptProblemConfig
from hessemsopt.problem_mpc_full import MPCFull22OptProblemConfig

from hessemsopt.pygmowrapper import PygmoPlugin

if __name__ == '__main__':
    # ### OptProblemConfig
    inputdata = factories.SignalFactory.defined_rand()
    optprob = MPCFull22OptProblemConfig(inputdata, pe_ratios=[1/3, 3])

    print('Get and set var setup')
    pprint(optprob.get_var_setup())
    varvec_filter = [200, 100, 0, 0.001, 20, -0.18]
    varvec_dzb = [1.5, 0.34, 1, 1, 1, 1, 0.5, 0.5, 1, 1, 0.1]
    varvec_dzp = [1.5, 0.34, 1, 1, 1, 1, 0.5, 0.5, 1, 1, 0.1]
    varvec_dzc = [1.5, 0.34, 1, 1, 1, 1, 0.5, 0.5, 1, 1, 0.1]
    varvec_fuzzy_red = [1.5, 0.34, 0.97, 0.9] + [0.5]*18
    varvec_fuzzy_full = [1.5, 0.34, 0.97, 0.9] + [0.5]*(18 + 24)
    varvec_mpc_22 = [1.5, 0.34, 0.97, 0.9] + [1, 0.5]
    optprob.set_vars(varvec_mpc_22)
    pprint(optprob.get_var_setup())

    archipelago.gen_population_tuples(optprob, 10)

    print('Simulate')
    x=time.time()
    optprob.simulate()
    y=time.time()
    print(f'Elapsed time: {y-x}s')
    optprob.simsetup.plot()

    print(f'Bounds: {tuple(optprob.get_bounds())}')
    print(f'Constraints: {tuple(optprob.get_constraints())}')
    print(f'Objective Value: {optprob.get_obj()}')
    print(optprob.get_extra_info())


    print('\n\nSetting up archipelago')
    x=time.time()
    pgwrapper = PygmoPlugin(archipelago.mpc(optprob))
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
