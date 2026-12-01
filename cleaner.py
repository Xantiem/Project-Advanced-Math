import numpy as np
import pandas as pd

in_ = "lynxhare.csv"
fout = "lynxhare_clean.csv"

missing = [-99.9, -999, -9999]   # codes used for "no data" in the raw file

raw = pd.read_csv(in_, sep=";")
raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]
raw.columns = [c.strip().lower() for c in raw.columns]
print(f"1. Loaded {raw.shape[0]} rows, columns: {list(raw.columns)}")

# Only keep categories model needs
df = raw[["year", "hare", "lynx"]].copy()

# Make numeric and replace missing-value codes by NaN
for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.replace(missing, np.nan)
df = df.dropna(subset=["year"]).astype({"year": int})

dups = df.year.duplicated().sum()
df = df.drop_duplicates("year").sort_values("year")
neg = int(((df[["hare", "lynx"]] < 0).any(axis=1)).sum())
df.loc[:, ["hare", "lynx"]] = df[["hare", "lynx"]].where(df[["hare", "lynx"]] >= 0)

# Longest consecutive stretch where BOTH series are present allowing at most `max_gap` consecutive missing years, which will be interpolated)
max_gap = 1
both = df.set_index("year")[["hare", "lynx"]]
best, cur, prev = (None, None), None, None
years = both.index[both.notna().all(axis=1)].tolist()
runs, run = [], [years[0]]
for y in years[1:]:
    if y - run[-1] - 1 <= max_gap:
        run.append(y)
    else:
        runs.append(run); run = [y]
runs.append(run)
run = max(runs, key=lambda r: r[-1] - r[0])
start, end = run[0], run[-1]

# Reindex to every year in the window and interpolate the short gap(s)
win = both.reindex(range(start, end + 1))
filled = win.isna().any(axis=1)
win = win.interpolate(method="linear")

# conver to thousands of pelts
win = win / 1000.0

# Outliers?
for c in ["hare", "lynx"]:
    z = (np.log(win[c]) - np.log(win[c]).mean()) / np.log(win[c]).std()
    flag = win.index[np.abs(z) > 2.5].tolist()
    print(f"{c}: years with |log z-score| > 2.5: {flag}")

# Save and summary stats
out = win.reset_index().rename(columns={"index": "year"})
out["interpolated"] = filled.to_numpy()
out.to_csv(fout, index=False)
print(out.describe().loc[["min", "max", "mean"]].round(2).to_string())