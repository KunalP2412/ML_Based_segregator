import calendar
import os
import re

import arxiv
import pandas as pd

CLASSES = {
    "Robotics": ("cat:cs.RO", "cs.RO"),
    "Software Engineering": ("cat:cs.SE", "cs.SE"),
    "Mathematics": ("cat:math.*", "math."),
    "Computer Vision": ("cat:cs.CV", "cs.CV"),
    "Computation and Language": ("cat:cs.CL", "cs.CL"),
}
MAIN_YEAR = 2023
SHIFT_YEAR = 2025
MAIN_PER_MONTH = 80
SHIFT_PER_MONTH = 10

client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def fetch(year, per_month):
    rows = []
    for label, (cat_query, primary_prefix) in CLASSES.items():
        for month in range(1, 13):
            last_day = calendar.monthrange(year, month)[1]
            start = f"{year}{month:02d}010000"
            end = f"{year}{month:02d}{last_day:02d}2359"
            query = f"{cat_query} AND submittedDate:[{start} TO {end}]"
            search = arxiv.Search(
                query=query,
                max_results=per_month,
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )
            try:
                for r in client.results(search):
                    if not r.primary_category.startswith(primary_prefix):
                        continue
                    rows.append(
                        {
                            "id": r.entry_id.split("/")[-1],
                            "text": clean(r.title + ". " + r.summary),
                            "label": label,
                            "published": r.published.strftime("%Y-%m-%d"),
                        }
                    )
            except Exception as e:
                print(f"failed: {label} {year}-{month:02d}: {e}")
            print(f"{year} {label} month {month:02d}: {len(rows)} rows so far")
    return pd.DataFrame(rows).drop_duplicates(subset="id")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    main_df = fetch(MAIN_YEAR, MAIN_PER_MONTH)
    main_df.to_csv("data/main.csv", index=False)
    print(main_df["label"].value_counts())

    shift_df = fetch(SHIFT_YEAR, SHIFT_PER_MONTH)
    shift_df.to_csv("data/shifted.csv", index=False)
    print(shift_df["label"].value_counts())

    print("Collection date:", pd.Timestamp.today().date())
