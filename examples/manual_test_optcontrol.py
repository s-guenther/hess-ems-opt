#!/usr/bin/env python3

import hesscontrol as hc
from hesscontrol import optimize_control as oc

if __name__ == '__main__':
    # ### OptProblemConfig
    inputdata = hc.SignalFactory.defined_rand()
    filtprob = oc.FilterOptProblemConfig(inputdata, pe_ratios=[1/3, 3])
    print('Get and set var setup')
    filtprob.get_var_setup()
    varvec = [200, 100, 0, 0.001, 20, -0.18]
    filtprob.set_vars(varvec)
    filtprob.get_var_setup()
    print('Simulate')
    filtprob.simulate()
    print(f'Bounds: {tuple(filtprob.get_bounds())}')
    print(f'Constraints: {tuple(filtprob.get_constraints())}')
    print(f'Objective Value: {filtprob.get_obj()}')
    # filtprob.simsetup.plot()
    filtprob.fitness(varvec)
    print(filtprob.get_extra_info())

    # ### pygmo Plugin
    filtopt = hc.OptAutoConfig.filter(inputdata, pe_ratios=(1/3, 3))
    # filtopt.solve()

    # ### ControlUDP

    dummy_breakpoint = True
