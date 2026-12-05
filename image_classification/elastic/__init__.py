import os
import sys

# Make the parent DeiT directory importable (models.py, datasets.py, engine.py, utils.py)
_DEIT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DEIT_ROOT not in sys.path:
    sys.path.insert(0, _DEIT_ROOT)
