"""Thin binding for the standalone C++ tracker."""
from ctypes import CDLL, c_void_p, c_int
from pathlib import Path

import numpy as np


class Policy:
    def __init__(self, library=None):
        self.locate = CDLL(str(library or Path(__file__).with_name("ball.so"))).locate
        self.locate.argtypes = (c_void_p, c_void_p, c_int)
        self.locate.restype = None

    def predict(self, window, motion=True):
        if (window.shape != (5, 288, 512, 3) or window.dtype != np.float32
                or not window.flags.c_contiguous):
            raise ValueError("expected contiguous float32 [5,288,512,3]")
        result = np.empty(2, np.float32)
        self.locate(window.ctypes.data, result.ctypes.data, int(motion))
        return result
