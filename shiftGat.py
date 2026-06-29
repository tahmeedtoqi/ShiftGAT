"""Compatibility launcher for the modular ShiftGAT package.

The original monolithic implementation has been split into the ``shiftgat``
package. Run this file or ``main.py`` to execute the same pipeline.
"""
from shiftgat.pipeline.run_pipeline import main


if __name__ == "__main__":
    main()
