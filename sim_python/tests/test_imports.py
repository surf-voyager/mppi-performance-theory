"""T0 — Import-clean smoke for the 4 core modules.

The 4 core modules (`auv_3d_decoupled`, `frenet`, `mppi_controller`,
`phi_auv`) must import cleanly.

A binary smoke gate. Any `ImportError`/`SyntaxError`/circular import will
fail this test; no further assertions are made on module contents.
"""

from __future__ import annotations


def test_modules_import_clean():
    """All 4 core modules import without error.

    The 4 core modules `auv_3d_decoupled`, `frenet`, `mppi_controller`,
    `phi_auv` must import without raising.
    """
    from sim_python.models import auv_3d_decoupled  # noqa: F401
    from sim_python.models import frenet  # noqa: F401
    from sim_python.models import phi_auv  # noqa: F401
    from mppi import mppi_controller  # noqa: F401
