from unittest.mock import MagicMock
_m = MagicMock()
def __getattr__(name): return getattr(_m, name)
