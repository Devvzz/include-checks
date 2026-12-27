"""Which country do the INCLUDE-2.0 questions really come from?

INCLUDE-2.0 (Romanou et al., EMNLP 2026) gives every exam question a country.
Part of its questions are identical to EXAMS (Hardalov et al., EMNLP 2020).
EXAMS contains exams that one country offers in several languages:

    North Macedonia: Macedonian, Albanian, Turkish
    Croatia:         Croatian, Serbian, Italian, Hungarian
    Hungary:         Hungarian, German, French, Spanish, Croatian, Serbian, Italian

This script finds those questions in INCLUDE-2.0 and compares the country label
with the country of the exam.

    pip install datasets
    python check_country_labels.py

It writes results/summary.csv and results/questions.csv.
"""
import csv
import io
import json
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

RAW = "https://raw.githubusercontent.com/mhardalov/exams-qa/main/data/exams/"
SUBSETS = {  # INCLUDE-2.0 subset -> language name in EXAMS
    "albanian": "Albanian", "turkish": "Turkish", "serbian": "Serbian", "italian": "Italian",
    "german": "German", "french": "French", "spanish": "Spanish",
    "croatian": "Croatian", "hungarian": "Hungarian", "macedonian": "North Macedonian",
}


def norm(text):
    """Letters and digits only, lower case."""
    return re.sub(r"[\W_]+", "", text.lower())


def load_exams():
    """All EXAMS questions by id, and for each id the languages of its parallel versions."""
    questions = {}
    for part in ("train", "dev", "test"):
        blob = urllib.request.urlopen(f"{RAW}multilingual/{part}.jsonl.tar.gz").read()
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            for member in tar.getmembers():
                if member.isfile() and member.name.endswith(".jsonl") and not Path(member.name).name.startswith("."):
                    for line in tar.extractfile(member).read().decode("utf-8").splitlines():
                        row = json.loads(line)
                        questions[row["id"]] = row
    twins = defaultdict(set)
    for line in urllib.request.urlopen(RAW + "parallel_questions.jsonl").read().decode("utf-8").splitlines():
        for qid, others in json.loads(line).items():
            twins[qid].update(questions[o]["info"]["language"] for o in others if o in questions)
    return questions, twins


def exam_country(language, twin_languages):
    """Country of the exam as far as the parallel versions show it, else None."""
    versions = (twin_languages | {language}) if twin_languages else set()
    if versions & {"North Macedonian", "Albanian"}:
        return "North Macedonia"
    if versions & {"German", "French", "Spanish"}:  # only Hungary offers these
        return "Hungary"
    if versions & {"Croatian", "Serbian", "Italian"}:
        return "Croatia or Hungary" if "Hungarian" in versions else "Croatia"
    return None


def main():
    from datasets import load_dataset

    questions, twins = load_exams()
    by_language = defaultdict(dict)
    for qid, row in questions.items():
        q = row["question"]
        key = (norm(q["stem"]), tuple(sorted(norm(c["text"]) for c in q["choices"])))
        by_language[row["info"]["language"]][key] = qid

    out = Path("results")
    out.mkdir(exist_ok=True)
    summary, details = [], []
    for subset, language in SUBSETS.items():
        rows = load_dataset("epfl-nlp/include-2.0", subset, split="test")
        n = Counter()
        for i, r in enumerate(rows):
            regional = r["regional_feature"] != "region_agnostic"
            n["rows"] += 1
            n["regional"] += regional
            qid = by_language[language].get((norm(r["question"]), tuple(sorted(norm(c) for c in r["choices"]))))
            if qid is None:
                continue
            country = exam_country(language, twins[qid])
            n["in_exams"] += 1
            if country and r["country"] not in country:
                n["wrong"] += 1
                n["wrong_regional"] += regional
            details.append([subset, i, r["regional_feature"], r["country"], country or "unclear", qid])
        summary.append([subset, n["rows"], n["in_exams"], n["wrong"], n["regional"], n["wrong_regional"]])
        print("{:11} {:6} rows, {:5} from EXAMS, {:5} with a wrong country; regional questions: {:5}, wrong {:5}".format(*summary[-1]))

    for name, head, body in (
        ("summary.csv", ["subset", "rows", "found_in_exams", "wrong_country", "regional_rows", "regional_wrong_country"], summary),
        ("questions.csv", ["subset", "row", "regional_feature", "country_in_include", "country_of_exam", "exams_id"], details),
    ):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head, *body])


if __name__ == "__main__":
    main()
