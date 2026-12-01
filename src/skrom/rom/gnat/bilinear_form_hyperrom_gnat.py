"""Sampled finite-element Jacobian-action assembly for GNAT.

TL;DR
-----
This module reuses the DEIM bilinear-form path for GNAT Jacobian samples.
"""

from skrom.rom.deim.bilinear_form_hyperrom_deim import BilinearFormHYPERROM_deim


class BilinearFormHYPERROM_gnat(BilinearFormHYPERROM_deim):
    """Assemble sampled Jacobian rows and map them to GNAT coordinates."""

    method = "gnat"

    def assemble_gnat(self, **kwargs):
        """Assemble the sampled Jacobian action."""
        return self.assemble_deim(**kwargs)


__all__ = ["BilinearFormHYPERROM_gnat"]
