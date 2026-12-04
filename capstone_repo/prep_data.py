import re

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
MIN_WORDS = 30

URL = re.compile(r"https?://\S+|www\.\S+")
CATEGORY = re.compile(r"\b(cs|stat|math|eess|q-bio|physics)\.[A-Za-z]{2}\b")
MATH = re.compile(r"\$[^$]*\$")
SPACES = re.compile(r"\s+")


def clean_text(text):
    text = URL.sub(" ", text)
    text = CATEGORY.sub(" ", text)
    text = MATH.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def load(path):
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str).map(clean_text)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    df = df.drop_duplicates(subset="text")
    return df.reset_index(drop=True)


main = load("data/main.csv")
shifted = load("data/shifted.csv")
shifted = shifted[~shifted["text"].isin(set(main["text"]))].reset_index(drop=True)

print("Main set:", len(main))
print(main["label"].value_counts())
print("Shifted set:", len(shifted))
print(shifted["label"].value_counts())
print(main["text"].str.split().str.len().describe())

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
main["label"].value_counts().plot(kind="bar", ax=axes[0], title="Main set")
shifted["label"].value_counts().plot(kind="bar", ax=axes[1], title="Shifted set")
for ax in axes:
    ax.set_xlabel("class")
    ax.set_ylabel("count")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)

train, temp = train_test_split(
    main, test_size=0.2, stratify=main["label"], random_state=SEED
)
val, test = train_test_split(
    temp, test_size=0.5, stratify=temp["label"], random_state=SEED
)

train.to_csv("data/train.csv", index=False)
val.to_csv("data/val.csv", index=False)
test.to_csv("data/test.csv", index=False)
shifted.to_csv("data/shifted_clean.csv", index=False)

print("train/val/test:", len(train), len(val), len(test))
