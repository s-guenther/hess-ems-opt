#!/usr/bin/env python3

from collections import OrderedDict
from itertools import chain
from pathlib import Path
from pprint import pformat

import numpy as np
import pandas as pd

from hessemssim import controllers as con
from hessemssim import simulation as sim
from hessemssim import storages as stor
from hessemssim import util
from hessemssim.util import ideal_energy
from hessemssim.util import rated_power_from_signal

from hessemsopt.util import weighted_random_value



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
        ub), population_fun*1]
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
        Implement the population functions
        
    *1
    The population functions are responsible for generating the initial
    population of a specific OptProblemConfig. They must all have the same
    signature: 
        population(
            (lower bound, upper bound),
            inputdata,
            base storage,
            peak storage,
        )
    They are responsible of the population generation for one dimension of the
    variable vector. I.e., each variable within the variable vector has its own
    function to randomly sample the dimension.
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
        ub_base = 1.2*ideal_energy*pe_sig/pe_base
        ub_peak = 1.2*ideal_energy
        self.vars['base-energy'] = [[1e-6, ub_base], e_base]
        self.vars['peak-energy'] = [[1e-6, ub_peak], e_peak]
        self.vars['base-init'] = [[0, 1], init_base]
        self.vars['peak-init'] = [[0, 1], init_peak]

        # link variable: set init energy content to soc == 1
        # is this reasonable or must *-init be an independent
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
        varsvec = self.limit_vars_to_bounds(varsvec)
        for encodedprop, val in zip(self.vars.keys(), varsvec):
            self._setattr_via_str(encodedprop, val)
        self._update_linked()

    def limit_vars_to_bounds(self, varsvec):
        """Compares the desired variable vector with the bounds and limits the
        input to the bounds if these are exceeded, so that lb <= x <= ub is
        satisfied."""
        limited = []
        for val, ((lb, ub), _) in zip(varsvec, self.vars.values()):
            sat_val = min(max(val, lb), ub)
            limited.append(sat_val)
        return limited

    def sample_candidate(self):
        """Uses the population generation functions encoded in the self.vars()
        dict and generates a randomly sampled candidate solution with the help
        of these functions. Returns as tuple of scalars."""
        candidate = tuple(
            pop_fcn(bounds, self.data, self.base, self.peak)
            for bounds, pop_fcn in self.vars.values()
        )
        return candidate
            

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
            type(self).__name__ +
            ', TS' +
            self.data.name
        )
        return name

    def get_extra_info(self):
        return self.get_info()


# ##
# ## Population functions for storage Base and Peak
# ##

def e_base(bounds, inputdata, bstor, pstor):
    """Calls `_storage()` with `stor_id=0`."""
    return 2.0*_storage(bounds, inputdata, bstor, pstor, stor_id=0)


def e_peak(bounds, inputdata, bstor, pstor):
    """Calls `_storage()` with `stor_id=1`."""
    return 2.0*_storage(bounds, inputdata, bstor, pstor, stor_id=1)


# ## Subroutines for the above two

# Dataframe that stores all relevant results from the loss study, to use the
# results obtained by ideal-dispatch optimization as initial values for the ems
# optimization 
_PRECOMPUTE_DF_PATH = (
    Path(__file__).parent.parent / "data" / "precompute_df.pkl"
)
_PRECOMPUTE_DF = pd.read_pickle(_PRECOMPUTE_DF_PATH)


def _storage(bounds, inputdata, bstor, pstor, stor_id):
    """There are two major hotspots - one is in the intersection of the
    pe-ratio lines, one is the dimension for one storage, some are in
    between. As an Option, use also optimum found in pre-study, by provding the
    data in a dataframe stored in the project folder, if the inputdata time
    series id matches one in the pre-study ts ids. `stor_id` can take two
    values: 0 for base storage, 1 for peak storage"""
    min_stor = min_stor_dim(inputdata, bstor, pstor)[stor_id]
    is_ts_present = _check_ts_avail_in_db(inputdata.name)
    if is_ts_present:
        ranges = (
            (min_stor, min_stor*1.2),
            (min_stor*1.2, min_stor*1.5),
            (min_stor*1.5, bounds[1]*1.2)
        )
        weights = (0.7, 0.2, 0.1)
    else:
        ranges = (
            (min_stor, min_stor*1.3),
            (min_stor*1.3, max(bounds[1]/1.2, min_stor*1.3)),
            (bounds[1]/1.2, bounds[1])
        )
        weights = (0.3, 0.3, 0.4)
    return weighted_random_value(ranges, weights)


def min_stor_dim(inputdata, bstor, pstor):
    """Returns the minimum (estimated) storage pair (e_base, e_peak), either by
    lookup, if the time series defined in `inputdata` is present in the
    `PRECOMPUTED_DF` or by intersection, if this is not the case (calls the
    adequate functions defined in this module)""" 
    is_ts_present = _check_ts_avail_in_db(inputdata.name)
    if is_ts_present:
        min_stor = _min_stor_dim_by_db(inputdata, bstor, pstor)
    else:
        min_stor = _min_stor_dim_by_intersect(inputdata, bstor, pstor)
    return min_stor


def _check_ts_avail_in_db(name):
    """Checks if the time series `name` in within the `PRECOMPUTE_DF`"""
    try:
        tsid = int(name.lstrip("ESTSS "))
    except ValueError:
        is_available = False
        return is_available
    is_available = tsid in _PRECOMPUTE_DF["tsid"]
    return is_available


def _min_stor_dim_by_db(inputdata, bstor, pstor):
    """Extracts the tsid from the input, searches for this id in PRECOMPUTE_DF
    and returns (energy_base, energy_peak) for the pairing that is determined
    by `bstor` and `pstor`"""
    tsid = int(inputdata.name.lstrip("ESTSS "))
    pe_base = max(abs(bstor.power))/bstor.energy
    pe_peak = max(abs(pstor.power))/pstor.energy
    pe_base_vec = [0.2, 0.4, 0.6]
    pe_peak_vec = [2, 3, 6]
    pe_base_select = _select_closest(pe_base_vec, pe_base)
    pe_peak_select = _select_closest(pe_peak_vec, pe_peak)
    pairing_str = f"{pe_base_select:.1f}-{pe_peak_select:d}"
    ebase, epeak = tuple(
        *_PRECOMPUTE_DF.query(
            f"tsid == {tsid} & pairing == {pairing_str}"
        )[["energy_b", "energy_p"]].to_numpy()
    )
    return ebase, epeak

def _select_closest(v, x):
    """selects the element in `v` that is closest to `x`"""
    return v[np.argmin(np.abs(v - x))]


def _min_stor_dim_by_intersect(inputdata, bstor, pstor):
    """Takes the P/E ratios of the storages by `bstor` and `pstor` as well as
    the pe ratio of the input by `inputdata` to calculate the energies at the
    intersection as a 2-tuple (energy_base, energy_peak) with linear
    algebra."""
    # extract pe ratios and power and energy from time series
    pe_base = np.max(np.abs(bstor.power))/bstor.energy
    pe_peak = np.max(np.abs(pstor.power))/pstor.energy
    e_ts = ideal_energy(inputdata.val, inputdata.dt)
    p_ts = np.max(np.abs(rated_power_from_signal(inputdata.val)))
    # make linear system and solve this one to get the energies
    Amat = np.array(
        [[1, 1],
         [pe_base, pe_peak]]
    )
    bvec = np.array([e_ts, p_ts])
    ebase, epeak = np.linalg.solve(Amat, bvec)
    return ebase, epeak


# ## initial state of energy functions

def init_base(_, __, ___, ____):
    """Initial SoE of base storage. Most is scratching 1, with some in
    [0.95, 1] and less in [0.95, 0.8]"""
    ranges = [(0.98, 1), (0.95, 0.98), (0.8, 0.95)]
    weights = [0.7, 0.25, 0.05]
    return weighted_random_value(ranges, weights)


def init_peak(_, __, ___, ____):
    """Initial SoE of peak storage. Most is scratching 1, with some in
    [0.9, 0.95] and less in [0.6, 0.9] """
    ranges = [(0.95, 1), (0.90, 0.95), (0.6, 0.90)]
    weights = [0.7, 0.25, 0.05]
    return weighted_random_value(ranges, weights)
