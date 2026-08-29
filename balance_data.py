import pandas as pd

df = pd.read_csv("gestures.csv")
print(df.columns.tolist())  # <-- add this line temporarily

target = 200
balanced = (
    df.groupby("label", group_keys=False)
    .apply(lambda x: x.sample(n=min(len(x), target), random_state=42))
    .reset_index(drop=True)
)

balanced.to_csv("gestures.csv", index=False)
print(balanced["label"].value_counts())