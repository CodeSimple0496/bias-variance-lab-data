import json
import os

output_path = r"d:\PROJECT 1 — Bias–Variance Lab (Real Data Version)\Elite_Econometrics_Lab.ipynb"

cells = []

# Title
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# 🎓 Elite Econometrics Lab (Master's Level)\n",
        "## Robustness Checks: Heteroscedasticity, Clustered SEs, & Hausman Test\n",
        "Taking the econometric analysis to the final academic standard using `statsmodels` and `linearmodels`."
    ]
})

# Imports
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "import statsmodels.api as sm\n",
        "import statsmodels.formula.api as smf\n",
        "from statsmodels.stats.diagnostic import het_breuschpagan\n",
        "from linearmodels.panel import PanelOLS, RandomEffects, compare\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n\n",
        "df = pd.read_csv('ICRISAT_Final_Modeling_Dataset.csv')\n",
        "features = ['TOTAL_CULTIVATED_AREA', 'DIVERSIFICATION_INDEX', 'COMMERCIAL_RATIO', 'HORTICULTURE_RATIO']\n",
        "df = df.dropna(subset=features + ['CPI', 'Year', 'State_Name']).copy()\n",
        "print(f'Engineered Dataset loaded: {df.shape}')"
    ]
})

# Setup Panel Data
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 🧩 STEP 1: Panel Data Preparation\n",
        "Strict econometric models require a MultiIndex (Entity, Time). Entity = `Dist_Name`, Time = `Year`."
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "panel_df = df.set_index(['Dist_Name', 'Year'])\n",
        "y = panel_df['CPI']\n",
        "X = sm.add_constant(panel_df[features])\n",
        "print(\"Panel Data Index configured successfully!\")"
    ]
})

# Breusch-Pagan Test
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 🔬 STEP 2: Heteroscedasticity Test (Breusch-Pagan)\n",
        "Testing if the variance of the errors is constant. If p-value < 0.05, we have heteroscedasticity, meaning standard OLS standard errors are invalid and we MUST use robust/clustered standard errors."
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Run a standard OLS first to get the residuals\n",
        "ols_model = sm.OLS(df['CPI'], sm.add_constant(df[features])).fit()\n\n",
        "bp_test = het_breuschpagan(ols_model.resid, ols_model.model.exog)\n",
        "labels = ['Lagrange multiplier statistic', 'p-value', 'f-value', 'f p-value']\n",
        "print(\"Breusch-Pagan Test Results:\")\n",
        "for stat, val in zip(labels, bp_test):\n",
        "    print(f\"{stat}: {val:.4e}\")\n\n",
        "if bp_test[1] < 0.05:\n",
        "    print(\"\\n🔥 Conclusion: p-value < 0.05. We have Heteroscedasticity. We must use Robust/Clustered SEs.\")\n",
        "else:\n",
        "    print(\"\\n✅ Conclusion: Homoscedasticity holds (rare in real data).\")"
    ]
})

# Clustered Standard Errors
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 🗺️ STEP 3: Clustered Standard Errors by State\n",
        "Because districts within a State share unobserved traits (weather grids, local politics), their errors are correlated. We \"cluster\" standard errors at the State level to prevent artificially tiny p-values (overconfidence)."
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Using statsmodels to cluster SEs by State_Name\n",
        "ols_clustered = sm.OLS(df['CPI'], sm.add_constant(df[features])).fit(cov_type='cluster', cov_kwds={'groups': df['State_Name']})\n",
        "print(\"OLS with State-Clustered Standard Errors:\\n\")\n",
        "print(ols_clustered.summary().tables[1])"
    ]
})

# Random Effects vs Fixed Effects
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## ⚖️ STEP 4: Fixed Effects (FE) vs Random Effects (RE)\n",
        "Using `linearmodels` to formally estimate the Entity-and-Time Fixed Effects model against the Random Effects model."
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Fixed Effects (Entity and Time)\n",
        "fe_model = PanelOLS(y, X, entity_effects=True, time_effects=True)\n",
        "fe_results = fe_model.fit(cov_type='clustered', cluster_entity=True)\n\n",
        "# Random Effects\n",
        "re_model = RandomEffects(y, X)\n",
        "re_results = re_model.fit()\n\n",
        "print(compare({'Fixed Effects': fe_results, 'Random Effects': re_results}))"
    ]
})

# Hausman Test
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 🏆 STEP 5: The Hausman Test\n",
        "The ultimate econometric showdown: Are the unobserved effects correlated with the features? \n",
        "- **H0:** Random Effects is consistent and efficient (preferred).\n",
        "- **H1:** Random Effects is inconsistent; we MUST use Fixed Effects."
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import numpy.linalg as la\n",
        "from scipy import stats\n\n",
        "def hausman(fe, re):\n",
        "    b = fe.params\n",
        "    B = re.params\n",
        "    v_b = fe.cov\n",
        "    v_B = re.cov\n",
        "    \n",
        "    # Drop constant (intercept) for comparison since FE absorbs it\n",
        "    common_coef = list(set(fe.params.index).intersection(re.params.index))\n",
        "    common_coef = [c for c in common_coef if c != 'const']\n",
        "    \n",
        "    b_diff = b[common_coef] - B[common_coef]\n",
        "    v_diff = v_b.loc[common_coef, common_coef] - v_B.loc[common_coef, common_coef]\n",
        "    \n",
        "    df = len(common_coef)\n",
        "    try:\n",
        "        chi2 = np.dot(np.dot(b_diff.T, la.inv(v_diff.values)), b_diff)\n",
        "        pval = stats.chi2.sf(chi2, df)\n",
        "        return chi2, df, pval\n",
        "    except la.LinAlgError:\n",
        "        # Sometimes non-positive definite matrix\n",
        "        return np.nan, df, np.nan\n\n",
        "chi2, dof, pval = hausman(fe_results, re_results)\n",
        "print(f\"Hausman Test Statistic: {chi2:.4f}\")\n",
        "print(f\"Degrees of Freedom: {dof}\")\n",
        "print(f\"P-Value: {pval:.4e}\\n\")\n\n",
        "if pval < 0.05:\n",
        "    print(\"🔥 Conclusion: Null hypothesis rejected (p < 0.05). Fixed Effects is REQUIRED. Random Effects is biased.\")\n",
        "else:\n",
        "    print(\"✅ Conclusion: Fail to reject null. Random Effects is consistent and preferred.\")"
    ]
})

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Elite_Econometrics_Lab.ipynb generated successfully!")
