"""Generate notebooks/01_eda.ipynb (then execute it with `make notebook`)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# Credit Card Fraud Detection: exploratory data analysis\n\n"
       "Dataset: 284,807 card transactions made by European cardholders over two days in "
       "September 2013 (ULB Machine Learning Group, via Kaggle). `V1`–`V28` are PCA components "
       "(the original features are confidential), `Time` is seconds since the first transaction, "
       "`Amount` is the transaction amount and `Class` is 1 for fraud."),
    code("import sys; sys.path.insert(0, '..')\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from fraud_detection.config import load_config\n"
         "from fraud_detection.data import load\n"
         "LEGIT, FRAUD = '#2a78d6', '#eb6834'\n"
         "plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,\n"
         "                     'axes.grid': True, 'grid.alpha': 0.25})\n"
         "df = load(load_config())\n"
         "df.shape"),
    code("df.describe().T[['mean', 'std', 'min', '50%', 'max']].round(3)"),
    md("## 1. Extreme class imbalance\n\nOnly 0.17% of transactions are fraud. A model that always "
       "answers *legitimate* is 99.83% accurate and catches nothing, so accuracy is useless here. "
       "We use **recall**, **precision** and the area under the precision-recall curve (**PR-AUC**)."),
    code("counts = df.Class.value_counts()\n"
         "print(counts.to_string(), f'\\nfraud rate: {df.Class.mean():.4%}')\n"
         "print(f'accuracy of always predicting legit: {1 - df.Class.mean():.4%}')\n"
         "fig, ax = plt.subplots(figsize=(5, 2.2))\n"
         "ax.barh(['Legit', 'Fraud'], counts.values, color=[LEGIT, FRAUD])\n"
         "for i, v in enumerate(counts.values): ax.text(v, i, f' {v:,}', va='center')\n"
         "ax.set_xscale('log'); ax.set_title('Transactions per class (log scale)'); plt.show()"),
    md("## 2. Amount\n\nAmounts are heavy-tailed. Frauds are not larger on average; many are tiny "
       "(card testing) — so the pipeline uses `log1p(Amount)`."),
    code("print(df.groupby('Class').Amount.describe().round(2))\n"
         "fig, ax = plt.subplots(figsize=(7, 3))\n"
         "bins = np.linspace(0, np.log1p(df.Amount.max()), 60)\n"
         "for c, col, lab in [(0, LEGIT, 'Legit'), (1, FRAUD, 'Fraud')]:\n"
         "    ax.hist(np.log1p(df.Amount[df.Class == c]), bins=bins, density=True, alpha=0.6, color=col, label=lab)\n"
         "ax.set(xlabel='log1p(Amount)', ylabel='density', title='Amount distribution by class'); ax.legend(); plt.show()"),
    md("## 3. Time of day\n\nThe data covers two days. Converting `Time` to hour of day shows legitimate "
       "volume drops at night while frauds do not, so the **fraud rate peaks at night**. The pipeline "
       "encodes hour cyclically (sin/cos) and drops raw `Time`, which would not generalise to new dates."),
    code("df['hour'] = (df.Time % 86400) // 3600\n"
         "rate = df.groupby('hour').Class.mean() * 100\n"
         "vol = df.groupby('hour').size()\n"
         "fig, axes = plt.subplots(1, 2, figsize=(11, 3))\n"
         "axes[0].bar(vol.index, vol.values, color=LEGIT); axes[0].set(title='Transactions per hour', xlabel='hour')\n"
         "axes[1].bar(rate.index, rate.values, color=FRAUD); axes[1].set(title='Fraud rate per hour (%)', xlabel='hour')\n"
         "plt.tight_layout(); plt.show()"),
    md("## 4. Which components separate fraud?\n\nCorrelation with `Class` is a quick first look; "
       "V14, V17, V12 and V10 are strongly negative for fraud."),
    code("corr = df.drop(columns=['hour']).corr()['Class'].drop('Class').sort_values()\n"
         "fig, ax = plt.subplots(figsize=(10, 3))\n"
         "ax.bar(corr.index, corr.values, color=[FRAUD if v > 0 else LEGIT for v in corr.values])\n"
         "ax.set_title('Correlation with Class'); plt.xticks(rotation=90); plt.show()"),
    code("top = corr.abs().sort_values(ascending=False).index[:6]\n"
         "fig, axes = plt.subplots(2, 3, figsize=(12, 5.5))\n"
         "for ax, c in zip(axes.ravel(), top):\n"
         "    lo, hi = df[c].quantile([0.001, 0.999])\n"
         "    b = np.linspace(lo, hi, 60)\n"
         "    ax.hist(df[c][df.Class == 0], bins=b, density=True, alpha=0.6, color=LEGIT, label='Legit')\n"
         "    ax.hist(df[c][df.Class == 1], bins=b, density=True, alpha=0.6, color=FRAUD, label='Fraud')\n"
         "    ax.set_title(c)\n"
         "axes[0, 0].legend(); plt.tight_layout(); plt.show()"),
    md("## 5. Data quality\n\nNo missing values. There are duplicated rows; they are kept because "
       "repeated identical transactions are plausible in card data and dropping them barely changes results."),
    code("print('missing values:', int(df.isna().sum().sum()))\n"
         "print('duplicated rows:', int(df.duplicated().sum()), '| duplicated frauds:', int(df[df.Class == 1].duplicated().sum()))"),
    md("## 6. Takeaways for modelling\n\n"
       "1. Split **stratified** so every split keeps the 0.17% fraud rate, and keep a test set untouched until the end.\n"
       "2. Apply **SMOTE only inside training folds** (imblearn Pipeline) — oversampling before the split leaks synthetic "
       "copies of test frauds into training and inflates scores.\n"
       "3. Evaluate with **PR-AUC, recall and precision**, and choose the decision threshold explicitly instead of using 0.5.\n"
       "4. Features: `log1p(Amount)`, cyclical hour of day, V1–V28 as is.\n\n"
       "Results: see `reports/model_comparison.md` and the dashboard."),
]
out = ROOT / "notebooks" / "01_eda.ipynb"
nbf.write(nb, out)
print("wrote", out)
