import json
import os

path = r"d:\PROJECT 1 — Bias–Variance Lab (Real Data Version)\Elite_Econometrics_Lab.ipynb"

with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

new_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import sys\n",
        "!{sys.executable} -m pip install linearmodels"
    ]
}

nb['cells'].insert(1, new_cell)

with open(path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Added dynamic pip install to notebook.")
