"""Linear forms for 3D beam vibration (Newmark, Rayleigh damping) (written by scikit-rom studio from beam_vibration.study.json)."""

import numpy as np
from skfem import LinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@LinearForm
def traction(v, w):
    return -1e5 * v[1]

FORMS = [traction]
