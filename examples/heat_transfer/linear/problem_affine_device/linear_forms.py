"""Linear forms for Thermal device with a stretched cooling channel (written by scikit-rom studio from affine_device.study.json)."""

import numpy as np
from skfem import LinearForm
from skfem.helpers import *  # noqa: F401,F403
from properties import *  # noqa: F401,F403


@LinearForm
def heat_source(v, w):
    return 1.0 * v

FORMS = [heat_source]
