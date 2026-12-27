"""Are the example questions of INCLUDE (first version) also in its test?

INCLUDE-base-44 (Romanou et al., ICLR 2025) has two parts per language: "test" and
a small "validation" part. The validation questions are the examples that a model
can be shown before the test (few-shot). They should not be test questions.

    pip install datasets
    python check_examples_in_test.py

It writes results/examples_in_test.csv.
"""
import csv
from pathlib import Path

NAME = "CohereLabs/include-base-44"


def key(row):
    """Question, four options and answer, letter for letter."""
    return tuple(row[c] for c in ("question", "option_a", "option_b", "option_c", "option_d", "answer"))


def main():
    from datasets import get_dataset_config_names, load_dataset

    table = []
    for language in get_dataset_config_names(NAME):
        try:
            data = load_dataset(NAME, language)
            test = [key(r) for r in data["test"]]
            examples = [key(r) for r in data["validation"]]
        except Exception as error:  # two listed names have no data behind them
            print(f"{language}: skipped ({type(error).__name__})")
            continue
        inside = sum(e in set(test) for e in examples)
        table.append([language, len(test), len(test) - len(set(test)), len(examples), inside])
    table.sort(key=lambda r: (-r[4] / max(1, r[3]), r[0]))
    for r in table:
        print("{:18} test {:4} ({} repeated), examples {:3}, of these in the test {:3}".format(*r))
    print(f"{sum(r[4] > 0 for r in table)} of {len(table)} languages, {sum(r[4] for r in table)} of {sum(r[3] for r in table)} examples")

    Path("results").mkdir(exist_ok=True)
    with open("results/examples_in_test.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["language", "test_rows", "repeated_in_test", "example_rows", "examples_in_test"], *table])


if __name__ == "__main__":
    main()
