# Lab L2 - pandas and matplotlib for AI data (tested: pandas 3.0, matplotlib 3.11)
import pandas as pd, numpy as np, io
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

csv = io.StringIO("""id,course,rating,review,date
1,AI101,5,Loved the RAG demo,2026-09-01
2,AI101,,Too fast,2026-09-03
3,ML200,4,Clear math,2026-09-03
3,ML200,4,Clear math,2026-09-03
4,ML200,2,  needs more code ,2026-10-11
5,AI101,4,Great agents lab,2026-10-12""")
df = pd.read_csv(csv, parse_dates=["date"])
print("1) shape", df.shape); print("   dtypes:", dict(df.dtypes.astype(str)))

print("2) missing per column:", df.isna().sum().to_dict())
print("   duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
df["rating"] = df["rating"].fillna(df["rating"].median())
df["review"] = df["review"].str.strip().str.lower()           # 3. string methods
df["n_words"] = df["review"].str.split().str.len()
print("3)\n", df[["id", "rating", "review", "n_words"]].to_string(index=False))

print("4) filter rating>=4:", df.loc[df["rating"] >= 4, "id"].tolist())   # 4. .loc

summary = df.groupby("course").agg(n=("id", "count"), avg=("rating", "mean"))  # 5. groupby
print("5)\n", summary.round(2))

teachers = pd.DataFrame({"course": ["AI101", "ML200"], "teacher": ["Rao", "Kim"]})
print("6) merge ->", df.merge(teachers, on="course", how="left")["teacher"].tolist())

monthly = df.set_index("date").resample("MS")["rating"].mean()  # 7. time series
print("7) monthly avg:", {d.strftime("%Y-%m"): v for d, v in monthly.round(2).items()})

# 8. pandas 3: copy-on-write -> chained assignment never edits the original
sub = df[df["course"] == "AI101"]
sub["rating"] = 0
print("8) original untouched:", df["rating"].tolist())

fig, ax = plt.subplots(figsize=(4, 3))           # 9. a chart for the scene
summary["avg"].plot.bar(ax=ax, color="#7c5cff"); ax.set_ylabel("avg rating")
fig.tight_layout(); fig.savefig("lab_l02_chart.png"); print("9) saved lab_l02_chart.png")

df.to_json("lab_l02_clean.jsonl", orient="records", lines=True, date_format="iso")
print("10) wrote JSONL rows:", sum(1 for _ in open("lab_l02_clean.jsonl")))   # 10. JSONL for LLM data
