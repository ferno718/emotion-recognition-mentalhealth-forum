"""
Builds data/processed_emotions.csv from the REAL GoEmotions dataset
(58k Reddit comments, Google Research, CC-BY-4.0), mapped down to our
9-category support-forum taxonomy.

Why GoEmotions:
  - It's Reddit text -> closer in register/length to forum posts than
    e.g. Twitter-based emotion datasets.
  - It includes emotions that show up a lot in peer-support contexts
    (grief, nervousness, relief, caring, disappointment, etc.), which
    plain 6-class datasets (joy/sadness/anger/fear/love/surprise) miss.
  - It's large (~58k rows) and freely available via the `datasets` lib.

Run this LOCALLY (needs internet access to huggingface.co):

    pip install datasets
    python data/download_dataset.py

It overwrites data/processed_emotions.csv with the real distribution.
Multi-labeled rows are expanded to one row per label (kept simple for a
single-label classical-ML classifier); rows labeled with more than 2
emotions are dropped as ambiguous.
"""

import os
import sys
import csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from emotion_taxonomy import GOEMOTIONS_TO_SUPPORT  # noqa: E402


def main():
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit(
            "Please `pip install datasets` first (see requirements.txt)."
        )

    print("Downloading GoEmotions ('simplified' config) from Hugging Face...")
    ds = load_dataset("go_emotions", "simplified")

    label_names = ds["train"].features["labels"].feature.names

    out_path = os.path.join(os.path.dirname(__file__), "processed_emotions.csv")
    n_written, n_dropped = 0, 0

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "emotion"])
        writer.writeheader()

        for split in ["train", "validation", "test"]:
            for row in ds[split]:
                labels = row["labels"]
                if len(labels) == 0 or len(labels) > 2:
                    n_dropped += 1
                    continue

                # Map each fine-grained label to our coarse taxonomy;
                # keep the row if all mapped labels agree (avoids
                # contradictory multi-label rows like joy+sadness).
                mapped = {
                    GOEMOTIONS_TO_SUPPORT[label_names[i]]
                    for i in labels
                    if label_names[i] in GOEMOTIONS_TO_SUPPORT
                }
                if len(mapped) != 1:
                    n_dropped += 1
                    continue

                emotion = next(iter(mapped))
                text = row["text"].strip().replace("\n", " ")
                if not text:
                    n_dropped += 1
                    continue

                writer.writerow({"text": text, "emotion": emotion})
                n_written += 1

    print(f"Wrote {n_written} rows -> {out_path}")
    print(f"Dropped {n_dropped} ambiguous/ multi-label/ unmapped rows")
    print("Done. Re-run models/train_models.py to retrain on the real data.")


if __name__ == "__main__":
    main()
