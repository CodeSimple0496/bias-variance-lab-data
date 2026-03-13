import json
import os

path = r"d:\PROJECT 1 — Bias–Variance Lab (Real Data Version)\Elite_Econometrics_Lab.ipynb"

with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find the imports cell and prepend sys.path
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'import statsmodels.api' in ''.join(cell['source']):
        new_source = [
            "import sys, site\n",
            "sys.path.append(site.getusersitepackages())\n"
        ] + cell['source']
        cell['source'] = new_source

with open(path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Injected sys.path to notebook.")
