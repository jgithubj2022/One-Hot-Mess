import pandas as pd
from preprocess import split_data, TARGET


df = pd.read_csv("support2.csv")
train_df, test_df = split_data(df)

groups = train_df.groupby("dzgroup")
grouped_outcomes = groups[TARGET]#labels for the group outcomes
category_summary = grouped_outcomes.agg( #agg
    patients = "size",
    deaths = "sum",
    mortality_rate = "mean"
)
category_summary["mortality_percent"] = (category_summary["mortality_rate"] * 100) #instead of giving decimal value multiply the mortality rate by 100 so we calculate our percentage of mortality via the patients

print(category_summary)