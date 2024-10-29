#!/usr/bin/env python

from collections import OrderedDict
from copy import deepcopy
from itertools import chain
from pprint import pformat

import numpy as np
import pygmo as pg

from hessemssim import controllers as con
from hessemssim import simulation as sim
from hessemssim import storages as stor
from hessemssim import util

from hessemsopt import population as pop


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
        probconf = FilterOptProblemConfig(*args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def deadzone(cls, *args, **kwargs):
        """Specific optimiser configuration for the RuleBasedOptProblemConfig
        (i.e. HESS with RuleBasedController). Returns configured PygmoPlugin
        object."""
        probconf = \
            DeadzoneOptProblemConfig(cls, *args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def fuzzy(cls, *args, **kwargs):
        """Specific optimiser configuration for the FuzzyOptProblemConfig
        (i.e. HESS with FuzzyController). Returns configured PygmoPlugin
        object."""
        probconf = FuzzyOptProblemConfig(cls, *args, **kwargs)
        return cls.default_constrained(probconf)

    @classmethod
    def mpc(cls, *args, **kwargs):
        """Specific optimiser configuration for the MPCOptProblemConfig
        (i.e. HESS with MPCController). Returns configured PygmoPlugin
        object."""
        probconf = MPCOptProblemConfig(cls, *args, **kwargs)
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

    def solve(self, wait=False):
        """Applies the specified optimisation algorithm with specified
        preferences to the specified optimisation problem.
        Starts a separate thread, i.e. the method returns immediately and the
        optimisation runs in the background. You can check the status with
        .get_solve_status() or you can pass as argument to solve wait=True."""
        self.archi.evolve()
        if wait:
            self.archi.wait()

    def evolve(self, *args, **kwargs):
        """Alias for self.solve()."""
        return self.solve(*args, **kwargs)

    def get_status(self):
        """Returns 'not initialized', 'idle', 'busy', 'idle_error',
        'busy_error' depending on the state of the archipelago"""
        return self.archi.status

    def get_opt_vars(self, island=0):
        """Returns best found decision vector as vector. Make sure the
        optimisation is finished before calling this method."""
        return self.archi.get_champions_x()[island]

    def get_opt_objvals(self, island=0):
        """Return objective value and corresponding constraint values of the
        best solution found by the optimisation. Make sure the optimisation
        is finished before calling this method."""
        return self.archi.get_champions_f()[island]

    def get_opt_para(self, island=0):
        """Return decision vector as dict. Make sure the optimisation is
        finished before calling this method."""
        x = self.get_opt_vars(island)
        udp = self._get_udp()
        varnames = udp.get_varnames()
        return {name: val for name, val in zip(varnames, x)}

    def get_opt_simsetup(self, island=0):
        """Returns the simulated simulation setup for the best found
        candidate solution, so you can query time series data or other
        integral results from the returned object. Make sure the optimisation
        is finished before calling this method."""
        x = self.get_opt_vars(island)
        udp = deepcopy(self._get_udp())
        udp.set_vars(x)
        udp.simulate()
        return udp.simsetup

    def _get_udp(self, island=0):
        island = self.archi[island]
        population = island.get_population()
        problem = population.problem
        udp = problem.extract(object)
        if not udp:
            udp = problem.extract(pg.unconstrain).inner_problem.extract(object)
        return udp


class OptProblemConfig:
    """This class describes the control and storage simulation as an
    optimisation problem. It acts as a wrapper or adapter between the
    optimisation framework and the simulation framework.

    The optimisation problem, i.e. the variables, boundaries, dependent
    variables, and objectives, is declared in an expressive and human
    read-able way. The class parses this information to convert between the
    numeric vector in and output of the optimisation framework and the
    properties and method return data structures of the simulation component
    objects.

    OptProblemConfig is intended to be a base class of a specialized
    derived variant. It defines an optimisation problem that states the
    energy capacity of base and peak storage as variables, the initial
    energy content of these storages as linked variables (soc = 1),
    the rated power of these storages as linked variables (with a fixed
    power to energy ratio). Also, the adequate fallback controller paras
    are set to linked variables. The objective is to minimize the normalized
    dimensions of the storage system. The constraints are defined in a way
    that the storage system must fulfil the input signal requirements at all
    times.

    While the problem formulation is basically complete in this base class,
    it is expected that the subclass extends the optimisation problem
    by the variables of the controller (i.e. controller properties) to
    optimise them as well.

    For this, there are 3 hook or template methods:
        (1) self._set_opt_problem()
        (2) self._set_storage_problem()
        (3) self._set_controller_problem()
    Method (1) simply calls (2) and (3). Method (2) defines the above
    described storage optimisation problem while (3) is the empty hook that
    is expected to be implemented in a subclass. But it is up to the
    developer to redefine the other methods as well.

    The optimisation problem is defined in the properties
        self.vars - OrderedDict: key: encoded_variable; val: [(lower bound,
        ub), population_fun]
        self.linked - OrderedDict: key: encoded_variable: val: (fun_to_apply,
                                   encoded_arg1, encoded_arg2, ...)
        self.obj - OrderedDict: key: encoded_variable; val: weight
        self.eqcon - OrderedDict: key: encoded_variable; val: right_hand_side
        self.ineqcon - OrderedDict: key: encoded_variable; val: right_hand_side
    The encoded variable has the format <component_name>-<property-name>.
    Components may be 'base', 'peak', 'controller', 'fallback' and 'results'.
    Property name may be any property name (case-sensitive) that this
    component has. E.g. 'base-energy' translates to self.Base.energy
    An example for a linked variable is
        self.linked['base-power'] = (lambda e: 3*e, 'base-energy')
    which means that the property self.Base.power is automatically changed
    and updated to 3*self.Base.energy

    The OptProblemConfig goose types the interface of a User Defined Problem
    of the pygmo framework. The following methods ensure the goose typing:
        .fitness(x)
        .get_bounds()
        .get_nec()
        .get_nic()
        .get_name()
        .get_extra_info()

    Things to do in the derived class:
        Redefine the class attribute _Controller.
        Implement the hook self._set_controller_problem
    """

    # Attributes defined within the class (not the object) to be able to
    # define specialize the instantiation of the default value of these
    # The subclasses should reimplement the attribute '_controller'
    _base = stor.UnifiedStorage()
    _peak = stor.UnifiedStorage()
    _fallback = con.PassthroughFallbackController()
    _controller = con.ProportionalController()

    def __init__(self, inputdata, base=None, peak=None,
                 fallback=None, controller=None, *,
                 pe_ratios=None, interprete_ratios='norm'):
        """Initialize an OptProblemConfig object.

        Input:
            inputdata:  object of class InputData
            base:       object of class Storage, optional, if not provided,
                        a storage object with default parameters will be loaded
            peak:       as base
            fallback:   object of class FallbackController, as base
            controller: object of class Controller, as base, each subclass
                        instantiates its specialized controller
            pe_ratio:   kw-only argument, optional, if set, a 2-tuple must
                        be provided with a pe-ratio/specific power for base
                        and peak storage. If not provided, the values of the
                        passed base and peak storage will be used. If
                        provided, energy and power of base and peak storage
                        will be overwritten with the ratios.
            interprete_ratios: 'norm' or 'abs', whether pe_ratio shall be
                        interpreted as absolute values or relative to the input
                        signal 

        Setting the pe_ratios and keeping the defaults of the other
        components will be reasonable in most cases as power and
        energy of the storages as well as the parameters of the controller
        will be subject to optimisation and overwritten anyway.
        It may be reasonable to provide a base and peak storage where only
        a non-default efficiency and self-discharge rate is set.
        """

        # Load standard configuration. If you subclass this class, you can
        # only change the class variables to get the new standard argument
        if base is None:
            base = self._base
        if peak is None:
            peak = self._peak
        if fallback is None:
            fallback = self._fallback
        if controller is None:
            controller = self._controller

        # write simulation components to object
        self.data = inputdata
        self.base = base
        self.peak = peak
        self.fb = fallback
        self.con = controller

        self._process_pe_ratios(pe_ratios, interprete_ratios, inputdata)

        self.simsetup = None

        # Init optimization related variables
        self.vars = OrderedDict()
        self.linked = OrderedDict()
        self.obj = OrderedDict()
        self.ineqcon = OrderedDict()
        self.eqcon = OrderedDict()

        # Define the optimisation problem
        # -- write to optimizsation related variables
        self._set_opt_problem()

    def _process_pe_ratios(self, pe_ratios, interprete_ratios, inputdata):
        if pe_ratios is None:
            self.pe_ratios = \
                (np.max(np.abs(self.base.power))/self.base.energy,
                 np.max(np.abs(self.peak.power))/self.peak.energy)
            return

        if interprete_ratios in ['abs', 'absolute']:
            pe_sig = 1
        elif interprete_ratios in ['norm', 'normalized']:
            spfs_kwargs = dict(signal=inputdata.val,
                               dt=inputdata.dt,
                               kind='symmetric')
            pe_sig = util.specific_power_from_signal(**spfs_kwargs)
        else:
            msg = f"'interprete_ratios' is '{interprete_ratios}'. Must be " \
                  f"'norm', 'normalized', 'abs' or 'absolute'."
            raise ValueError(msg)

        pe_base = pe_ratios[0]*pe_sig
        pe_peak = pe_ratios[1]*pe_sig
        self.base.power = pe_base
        self.peak.power = pe_peak
        self.base.energy = 1
        self.peak.energy = 1
        self.pe_ratios = [pe_base, pe_peak]

    def _set_opt_problem(self):
        """Called at the end of __init__(). Responsible for defining the
        optimisation problem. By default, it calls _set_storage_problem() to
        define all related variables, boundaries, links, constraints and
        objectives related to the storage. Further, it calls
        _set_controller_problem(), an empty hook which should be implemented
        by the subclass, adding controller specific variables etc.
        You may choose to reimplement any of these methods, but the
        intention is to only implement _set_controller_problem()."""
        self._set_storage_problem()
        self._set_controller_problem()

    def _set_storage_problem(self):
        """Called by _set_opt_problem. Responsible for defining the storage
        related optimisation problem. By default, it defines all related
        variables, boundaries, links, constraints and objectives related to
        the storage. The method _set_controller_problem(), is responsible
        for setting the controller related vars etc., an empty hook intended
        to be implemented by the subclass."""

        # # Variables, bounds, and linked variables
        # bounds are set a way that one storage would be able to act alone
        # This is estimated by determining the ideal single storage energy
        # and multiplying the result with factor 1.5 to (over-)compensate
        # potential losses

        sig, dt = self.data.val, self.data.dt
        ideal_energy = util.ideal_energy(sig, dt)
        ideal_power = np.max(np.abs(sig))
        pe_base, pe_peak = self.pe_ratios
        pe_sig = ideal_power/ideal_energy
        ub_base = 1.5*ideal_energy*np.max([1, pe_sig/pe_base])
        ub_peak = 1.5*ideal_energy*np.max([1, pe_sig/pe_peak])
        self.vars['base-energy'] = [[0, ub_base], pop.base]
        self.vars['peak-energy'] = [[0, ub_peak], pop.peak]
        self.vars['base-init'] = [[0, 1], pop.init]
        self.vars['peak-init'] = [[0, 1], pop.init]

        # link variable: set init energy content to soc == 1
        # Todo: is this reasonable or must *-init be an independent
        #  variable. For optimal control, linking is valid, as this would be
        #  the soc of the original single storage. Non-optimal controllers
        #  with non-optimal storage sizes might decide to lower the init
        #  value. E.g. a filter controller may charge peak in the beginning
        #  to allow a good initial value for base. But then again this might
        #  be catched by the fallback controller
        #  For now: keep as is, investigate results, reconsider
        #  Reconsidered... made this variables. but initialisation should
        #  follow energy of storages
        # self.linked['base-init'] = (lambda e: 1*e, 'base-energy')
        # self.linked['peak-init'] = (lambda e: 1*e, 'peak-energy')

        # link variable: retain power to energy ratio
        self.linked['base-power'] = (lambda e: pe_base*e, 'base-energy')
        self.linked['peak-power'] = (lambda e: pe_peak*e, 'peak-energy')

        # link variable: fallback controller power and energy
        self.linked['fallback-energy_base'] = (lambda e: 1*e, 'base-energy')
        self.linked['fallback-energy_peak'] = (lambda e: 1*e, 'peak-energy')
        self.linked['fallback-power_base'] = (lambda p: 1*p, 'base-power')
        self.linked['fallback-power_peak'] = (lambda p: 1*p, 'peak-power')

        # # set objective
        self.obj['results-total_norm_dim'] = 1

        # # set constraints
        self.ineqcon['results-norm_mismatch'] = 1e-6
        self.ineqcon['results-max_mismatch'] = 1e-6
        self.ineqcon['results-n_mismatch'] = 1e-6

    def _set_controller_problem(self):
        """Hook that should be used by the subclasses to define the
        controller variables and similar. See also _set_opt_problem and
        _set_storage_problem for further information."""
        pass

    def _update_linked(self):
        """Parses all variables defined in self.linked and adjusts and
        updates these with the specified update function.
        self.linked is a dictionary. An example for a linked variable is
            self.linked['base-power'] = (lambda e: 3*e, 'base-energy')
        which means that the property self.Base.power is automatically changed
        and updated to 3*self.Base.energy"""
        for encodedprop, (func, *varstrings) in self.linked.items():
            varvals = [self._getattr_via_str(vs) for vs in varstrings]
            linkedval = func(*varvals)
            self._setattr_via_str(encodedprop, linkedval)

    def get_vars(self):
        """Return the current set of variables as a tuple containing the
        numeric values (The tuple represents the variable vector.)."""
        return (self._getattr_via_str(enprop) for enprop in self.vars.keys())

    def get_varnames(self):
        """Return a tuple of variable names, containing the string encodings
        of these variables"""
        return self.vars.keys()

    def get_var_setup(self):
        """Returns a dictionary of all variables, where key is the encoded
        variable name and val is the corresponding value of that variable."""
        names = self.get_varnames()
        vals = self.get_vars()
        varsetup = OrderedDict()
        for name, val in zip(names, vals):
            varsetup[name] = val
        return varsetup

    def set_vars(self, varsvec):
        """Takes an input variable vector (must be iterable), and uses the
        internal property self.vars to parse this vector and write the
        information to the correct dictionaries or objects. calls
        _update_linked() at the end, to update dependent variables as well."""
        for encodedprop, val in zip(self.vars.keys(), varsvec):
            self._setattr_via_str(encodedprop, val)
        self._update_linked()

    def get_bounds_as_2_tuples(self):
        """Returns the boundaries (lower, upper) of the variables as an
        n-tuple of 2-tuples, I.e. ((lb1, ub1), (lb2, ub2), ...). n is the
        number of variables defined by the optimisation problem"""
        return [item[0] for item in self.vars.values()]

    def get_lb(self):
        """Get the lower bounds of all variables as tuple (representing a
        numeric vector). I.e. (lb1, lb2, ...)"""
        return (bound[0] for bound in self.get_bounds_as_2_tuples())

    def get_ub(self):
        """Get the upper bounds of all variables as tuple (representing a
        numeric vector). I.e. (ub1, ub2, ...)"""
        return (bound[1] for bound in self.get_bounds_as_2_tuples())

    def set_bounds(self, bounds):
        """Takes an n-tuple of 2-tuples, I.e. ((lb1, ub1), (lb2, ub2), ...),
        where n is the number of variables and writes this into the
        object (into self.vars)."""
        for varname, bound in zip(self.vars.keys(), bounds):
            self.vars[varname][0] = bound

    def get_obj(self):
        """Return the objective value of the specific configuration.
        self.simulate() has to executed in advance to be able to retrieve an
        objective value. The objective is defined by self.obj."""
        objval = 0
        for enprop, weight in self.obj.items():
            objval += self._getattr_via_str(enprop)*weight
        return objval

    def get_constraints(self):
        """Returns the constraint values that are defined in self.eqcon and
        self.ineqcon concatenated as a single tuple representing a numeric
        vector. Call self.get_n_*con() to know how many constraints are
        equality and how many are inequality constraints.
        self.simulate() has to executed in advance to be able to retrieve
        constraint values."""
        chain_fi = chain.from_iterable
        convec = (self._getattr_via_str(enprop) - rhs
                  for enprop, rhs
                  in chain_fi([self.eqcon.items(), self.ineqcon.items()]))
        return convec

    def get_n_con(self):
        """Return number of total eq and ineq constraints."""
        return len(self.eqcon) + len(self.ineqcon)

    def get_n_eqcon(self):
        """Return number of equality constraints."""
        return len(self.eqcon)

    def get_n_ineqcon(self):
        """Return number of inequality constraints."""
        return len(self.ineqcon)

    def simulate(self):
        """Uses the current configuration written to self.basepara,
        self.peakpara, self.controller, self.fallback, self.inputdata to
        construct a SimSetup object, simulate it, and write it to the
        object. Needs to be executed in advance before being able of
        retrieving objective values and constraint values."""

        # simsetup = sim.SimSetup(self.inputdata, )
        simsetup = sim.SimSetup(self.data, self.base, self.peak,
                                self.con, self.fb)
        simsetup.simulate()
        self.simsetup = simsetup
        # Deferred: hash input and output and check if already simulated?

    def get_info(self):
        """Returns info string about:
                varsetup, varbounds, objval, convals"""
        varsetup = self.get_var_setup()
        varbounds = self.vars
        objval = self.get_obj()
        convals = tuple(self.get_constraints())
        out = '#####  Variable Values ##### \n ' + \
              pformat(dict(varsetup)) + '\n\n' + \
              '##### Variable Bounds ##### \n ' + \
              pformat(dict(varbounds)) + '\n\n' + \
              '##### Objective Val ##### \n ' + \
              pformat(objval) + '\n\n' + \
              '##### Constraint Vals ##### \n' + \
              pformat(convals)
        return out

    def _getattr_via_str(self, encodedprop):
        """Takes an encoded variable string, decodes it and returns the
        value, e.g. it converts the string self._getattr_via_str(
        'base-energy') into getattr(self.basepara, 'energy')"""
        obj, propstr = self._setgetattr_common(encodedprop)
        return getattr(obj, propstr)

    def _setattr_via_str(self, encodedprop, val):
        """Sets the value of a property provided as an encoded variable
        string.e.g. it converts the string self._setattr_via_str(
        'base-energy', val) into setattr(self.basepara, 'energy', val)
        """
        obj, propstr = self._setgetattr_common(encodedprop)
        setattr(obj, propstr, val)

    def _setgetattr_common(self, encodedprop):
        """Common functionality for _setattr_via_str and _get_attr_via_str
        is excluded into this method."""
        objstrlist = ['base', 'peak', 'controller', 'fallback']
        objlist = [self.base, self.peak, self.con, self.fb]

        objstr, propstr = encodedprop.split('-')
        if objstr in objstrlist:
            obj = objlist[objstrlist.index(objstr)]
        elif objstr == 'results':
            obj = self.simsetup.results.sim
        else:
            raise ValueError('Unknown encoded object to query.')

        return obj, propstr

    # ### goose typed pygmo udp methods

    def fitness(self, x):
        # TODO maybe a deepcopy of self.config is neccessary as set_vars
        #  write information into the object. In a parallel execution these
        #  might interfere with one another. On the other hand, by forking
        #  the process the whole stack will probably get copied.
        self.set_vars(x)
        self.simulate()
        objval = self.get_obj()
        convals = self.get_constraints()
        return objval, *convals

    def get_bounds(self):
        return [tuple(self.get_lb()), tuple(self.get_ub())]

    def get_nec(self):
        return self.get_n_eqcon()

    def get_nic(self):
        return self.get_n_ineqcon()

    def get_name(self):
        name = (
            'Controller: ' +
            type(self.con).__name__ +
            'Time Series: ' +
            self.data.name
        )
        return name

    def get_extra_info(self):
        return self.get_info()


class FilterOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a FilterController
    simulation."""
    # Which controller shall be used
    _controller = con.FilterController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        # bounds empiracally set, should be generous and should not restrict
        # search space
        # self.vars['controller-k'] = [0, 10]
        # self.vars['controller-fcut'] = [0, 2]
        self.vars['controller-gain'] = [[0, 0.1], pop.filter_gain]
        self.vars['controller-fcut'] = [[0, 0.2], pop.filter_fcut]
        self.vars['controller-ref'] = [
            [0, 1.5*util.ideal_energy(self.data.val, self.data.dt)],
            pop.filter_ref
        ]
        self.vars['controller-finit'] = [
            [1.5*np.min(self.data.val), 1.5*np.max(self.data.val)],
            pop.filter_finit
        ]
        # Todo: schould controller-finit be linked variable to reduce search
        #  space? (See Issue03 in wiki)


class DeadzoneOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a RuleBasedController
    simulation."""
    # Which controller shall be used
    _controller = con.DeadzoneController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        raise NotImplementedError


class FuzzyOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a FuzzyController
    simulation."""
    # Which controller shall be used
    _controller = con.FuzzyController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        raise NotImplementedError


class MPCOptProblemConfig(OptProblemConfig):
    """Implements the specific optimisation problem for a MPCController
    simulation."""
    # Which controller shall be used
    _controller = con.MPCController()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_controller_problem(self):
        raise NotImplementedError
