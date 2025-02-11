#!/usr/bin/env/python3

import logging
import os
import sys
import time

from datetime import datetime
import dill

from hessemsopt import factories
from hessemsopt import archipelago
from hessemsopt.problem_filter import FilterOptProblemConfig
from hessemsopt.problem_deadzone import DeadzoneBaseOptProblemConfig
from hessemsopt.problem_deadzone import DeadzonePeakOptProblemConfig
from hessemsopt.problem_deadzone import DeadzoneCombinedOptProblemConfig
from hessemsopt.problem_fuzzy import FuzzyReducedOptProblemConfig
from hessemsopt.problem_fuzzy import FuzzyFullOptProblemConfig
from hessemsopt.problem_mpc import MPC22FullOptProblemConfig
from hessemsopt.pygmowrapper import PygmoPlugin


SIGNAL = factories.SignalFactory.defined_rand()
PROBLEM_CONFIG = FuzzyReducedOptProblemConfig
ARCHI_GEN_FCN = archipelago.filter
PE_RATIOS = (1/3, 3)


def measure_performance(
    archi_gen_fcn=ARCHI_GEN_FCN,
    prob_config=PROBLEM_CONFIG,
    signal=SIGNAL,
    pe_ratios=PE_RATIOS,
    tstop=3600*30,
    n_evo_per_round=5,
    n_improve_cmp=20,
    filename="archipelago",
    backup_files=True,
):
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),  # Print to console
            logging.FileHandler(f"{filename}.log")   # Write to file
        ]
    )

    # ## Load or generate archipelage
    timestamp = datetime.now().strftime("%d.%m.%y-%H:%M:%S")
    try:
        # load pgwrapper
        tstart = time.time()
        with open(f"{filename}.pkl", 'rb') as file:
            pgwrapper = dill.load(file)
        logging.info(f"\n{timestamp}:\nLoading archipelago file... ")
        tend = time.time()
        logging.info(f"... done. [{tend-tstart:.2f}s]\n\n")
    except FileNotFoundError:
        # generate pgwrapper and save
        optprob = prob_config(signal, pe_ratios=pe_ratios)
        tstart = time.time()
        logging.info(f"\n{timestamp}:\nSetting up archipelago ... ")
        pgwrapper = PygmoPlugin(archi_gen_fcn(optprob))
        tend = time.time()
        logging.info(f"... done. [{tend-tstart:.2f}s]\n\n")
        with open(f"{filename}.pkl", 'wb') as file:
            dill.dump(pgwrapper, file)


    # ## Setup evolving archipelage
    logging.info(pgwrapper.archi)

    logging.info("\n\nEvolving archipelago...\n")

    # Define header and format
    header = f"{' ':>20} {'t(abs)':>8} {'t(diff)':>7} {'CPULoad1':>8} {'CPULoad5':>8} {'Evolve':>6} {'Obj.d':>8} {'Obj.s':>8} {'Improve':>8} {'Ebase':>6} {'Epeak':>6} {'Etotal':>6} {'Pbase':>6} {'Ppeak':>6} {'Ptotal':>6}"
    divider = "-" * len(header)
    # Print the header once
    logging.info(header)
    logging.info(divider)

    has_converged = False
    evo = 0
    obj_list = [1e100]*n_improve_cmp
    # ## Evolve in a loop and save results
    while not ((time.time() - tstart > tstop) or has_converged):
        # Evolve...
        pgwrapper.archi.evolve(n_evo_per_round)
        cpu_load1, cpu_load5, _ = os.getloadavg()
        pgwrapper.archi.wait()
        tlast, tend = tend, time.time()
        timestamp = datetime.now().strftime("%d.%m.%y-%H:%M:%S")

        # Get data
        optsetup = pgwrapper.get_opt_simsetup()
        eb = optsetup.base.energy
        pb = optsetup.base.power[1]
        ep = optsetup.peak.energy
        pp = optsetup.peak.power[1]
        etotal = eb + ep
        ptotal = pb + pp
        dim_obj = pgwrapper.get_opt_objvals()[0]
        opt_obj = min(pgwrapper.archi.get_champions_f())[0]
        obj_list.append(opt_obj)
        improvement = 1 - obj_list[-1]/obj_list[-n_improve_cmp]
        evo += n_evo_per_round

        # Print data
        logging.info(f"{timestamp:>20} {tend-tstart:8.2f} {tend-tlast:7.2f} {cpu_load1:8.2f} {cpu_load5:8.2f} {evo:6d} {dim_obj:8.4f} {opt_obj:8.4f} {improvement:8.4f} {eb:6.3f} {ep:6.3f} {etotal:6.3f} {pb:6.3f} {pp:6.3f} {ptotal:6.3f}")

        # Check optimisation convergence
        has_converged = improvement <= 0.001

        # write result to file
        with open(f"{filename}.pkl", 'wb') as file:
            dill.dump(pgwrapper, file)

        if backup_files:
            timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
            backupname = f"{filename}_{timestamp}.pkl"
            with open(backupname, 'wb') as file:
                dill.dump(pgwrapper, file)

    print("\n\n")
    print(pgwrapper.archi)
    pgwrapper.archi.wait_check()

    if has_converged:
        print(f"\nEvolution converged after {(tend-tstart)/60:.2f}min.\n")
    else:
        print(f"\nEvolution aborted after {(tend-tstart)/60:.2f}min.\n")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        FILENAME = sys.argv[1]
        measure_performance(filename=FILENAME)
    else:
        measure_performance()
