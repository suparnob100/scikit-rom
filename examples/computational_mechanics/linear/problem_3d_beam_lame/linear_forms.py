"""Linear forms for Clamped 3D beam with Lamé parameters and three face loads (written by scikit-rom studio from beam_lame.study.json)."""

import numpy as np
from skfem import LinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@LinearForm
def load_top(v, w):
    return dot(w.n, v)

@LinearForm
def load_left(v, w):
    return dot(w.n, v)

@LinearForm
def load_right(v, w):
    return dot(w.n, v)

FORMS = [load_top, load_left, load_right]
