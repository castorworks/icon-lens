"""Use the same CPU thread limits as the desktop launcher."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "3"
