"""Sampled finite-element residual assembly for GNAT.

TL;DR
-----
This module reuses the DEIM linear-form path for GNAT residual samples.
"""

from skrom.rom.deim.linear_form_hyperrom_deim import LinearFormHYPERROM_deim


class LinearFormHYPERROM_gnat(LinearFormHYPERROM_deim):
    """Assemble sampled residual rows and map them to GNAT coordinates."""

    method = "gnat"

    def assemble_gnat(self, **kwargs):
        """Assemble the sampled residual vector."""
        return self.assemble_deim(**kwargs)


__all__ = ["LinearFormHYPERROM_gnat"]
