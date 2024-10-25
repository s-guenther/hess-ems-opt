#!/user/bin/env python3

import numpy as np
from scipy import interpolate

from hessemssim import InputData


class SignalFactory:
    """Provides static methods which return signals as an InputData object"""

    @classmethod
    def defined_rand(cls):
        np.random.seed(42)
        xp = np.linspace(1, 1000, 20)
        yp = -(np.random.random(np.size(xp)) - 0.2)
        x = np.linspace(1, 1000, 1000)
        y = interpolate.pchip_interpolate(xp, yp, x)
        y = y/np.max(np.abs(y))
        integral = np.abs(np.sum(y))
        x = x/integral
        return InputData(x, y)

    @classmethod
    def steps(cls, upsample=None):
        x = [0, 1, 2, 3, 4, 5, 6, 7]
        y = [-1, -1, -2, -1, 2, -2, -0, -1]
        if upsample:
            xx = np.linspace(x[0], x[-1], upsample * (len(x) - 1) + 1)
            fint = interpolate.interp1d(x, y, kind='next')
            yy = fint(xx)
            x, y, = xx, yy
        return InputData(x, y)
