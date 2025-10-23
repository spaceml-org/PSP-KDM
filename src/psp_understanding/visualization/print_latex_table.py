import pandas as pd

df = pd.read_csv("runs/psp_statistics_spc_print.csv")

df = df.drop(["std", "p0.1", "p1", "p5", "p10", "p90", "p95", "p99", "p99.9"], axis = 1)

df = df[["Unnamed: 0", "min", "max", "mean", "p25", "p50", "p75"]]

df.to_latex(
    "latextable.tex",
    index=False,
    float_format="%.2e".__mod__,  # 2 decimal places
    caption="Student Scores with 2 Decimal Places"
) 
   