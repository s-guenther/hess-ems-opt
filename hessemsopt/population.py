#!/usr/bin/env python3
"""
Defines functions that are responsible for generating the initial population of
a specific OptProblemConfig. They all have the same signatur:

    population(
        (lower bound, upper bound),
        inputdata,
        base storage,
        peak storage,
    )

And are responsible of the population generation for one dimension of the
variable vector. I.e. each variable within the variable vector has its own
function to randomly sample the dimension.

"""

# Storage Base and Peak

def base(bounds, inputdata, bstor, pstor):
    pass

def peak(bounds, inputdata, bstor, pstor):
    pass

def init(bounds, inputdata, bstor, pstor):
    pass


# Filter Controller

def filter_gain(bounds, inputdata, bstor, pstor):
    pass

def filter_fcut(bounds, inputdata, bstor, pstor):
    pass

def filter_ref(bounds, inputdata, bstor, pstor):
    pass

def filter_finit(bounds, inputdata, bstor, pstor):
    pass
