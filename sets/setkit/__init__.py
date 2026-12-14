"""setkit: shared film-set generators (stone, floor, timber, metal, glass, scatter, fire, victorian, mats). Read setkit/README.md.

    import setkit                      # the sets folder must be on sys.path (test_part.py and the assemblers put it there)
    from setkit import stone, floor, timber, metal, glass, scatter, fire, mats
"""
from . import core, mats, stone, floor, timber, metal, glass, scatter, fire, victorian  # noqa: F401
