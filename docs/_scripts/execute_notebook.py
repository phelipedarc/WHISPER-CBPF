"""Execute a tutorial notebook in place, keeping its outputs (Read the Docs only renders them).

    CUDA_VISIBLE_DEVICES=0 JAX_ENABLE_X64=1 python docs/_scripts/execute_notebook.py docs/tutorials/tde_otter.ipynb
"""
import sys
import time
from pathlib import Path

import nbclient
import nbformat

path = Path(sys.argv[1]).resolve()
nb = nbformat.read(path, as_version=4)
t0 = time.time()
try:
    nbclient.NotebookClient(nb, timeout=3600, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}}).execute()
finally:
    nbformat.write(nb, path)
    print(f"{path.name}: executed in {time.time() - t0:.0f} s")
