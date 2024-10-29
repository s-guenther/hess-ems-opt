#!/usr/bin/env python3

from hessemsopt import factories
from hessemsopt import problem
from hessemsopt import archipelago

if __name__ == '__main__':
    # ### OptProblemConfig
    inputdata = factories.SignalFactory.defined_rand()
    filtprob = problem.FilterOptProblemConfig(inputdata, pe_ratios=[1/3, 3])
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

    # ### pygmo Plugin
    filtopt = archipelago.OptAutoConfig.filter(inputdata, pe_ratios=(1/3, 3))
    # filtopt.solve()

    # ### ControlUDP

    dummy_breakpoint = True
