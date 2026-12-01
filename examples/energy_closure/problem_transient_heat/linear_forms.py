"""Linear forms for 2D transient heat with a Gaussian source (written by scikit-rom studio from transient_heat.study.json)."""

import numpy as np
from skfem import LinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@LinearForm
def source(v, w):
    x = w.x
    return np.exp(-((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) / (2.0 * 0.12 ** 2)) * v

FORMS = [source]
