# Checks of INCLUDE, a test for AI models

INCLUDE uses real exam questions to measure what AI models know in many languages. I look for mistakes in its data. Two checks are done.

## 1. INCLUDE-2.0: at least 4,742 questions have the wrong country

[INCLUDE-2.0](https://huggingface.co/datasets/epfl-nlp/include-2.0) (2026) gives every question a country, because it wants to show what models know about each region. I compared it with [EXAMS](https://github.com/mhardalov/exams-qa) (2020), an older collection of school-leaving exams that is partly inside INCLUDE-2.0. In six languages the country follows the language and not the exam:

| Subset | Country in INCLUDE-2.0 | Questions | From another country's exam | Regional questions | From another country's exam |
|---|---|---:|---:|---:|---:|
| Albanian | Albania | 1,973 | 1,112 (North Macedonia) | 325 | 303 |
| Serbian | Serbia | 1,362 | 1,299 (Croatia, some Hungary) | 378 | 366 |
| Turkish | Turkey | 2,715 | 1,184 (North Macedonia) | 923 | 338 |
| Italian | Italy | 4,277 | 868 (Croatia, some Hungary) | 1,127 | 166 |
| German | Germany | 1,602 | 176 (Hungary) | 519 | 13 |
| French | France, Canada | 1,736 | 103 (Hungary) | 295 | 7 |

"Regional" means every question that is not marked `region_agnostic`. In the Croatian subset, 31 of 2,317 questions come from the Hungarian exam; they are not in the total.

Examples:

| Row | Country in INCLUDE-2.0 | Question (translated) | Exam from |
|---|---|---|---|
| albanian 1001 | Albania | Who wrote "Goce", the first Macedonian opera? | North Macedonia |
| turkish 82 | Turkey | Which false name did the Macedonian revolutionary Goce Delčev use? | North Macedonia |
| serbian 25 | Serbia | Which list of Croatian prime ministers is in the right order? | Croatia |
| italian 2516 | Italy | Which politician planned the end of the war in Croatia with UN troops (UNPROFOR)? | Croatia |
| french 1548 | France | Which Hungarian lake attracts the most foreign tourists? | Hungary |
| german 1308 | Germany | Which holiday centre in Hungary has the most visitors? | Hungary |

**Why:** some countries offer the same exam in several languages. The EXAMS paper (section 3.1) names North Macedonia (Macedonian, Albanian, Turkish), Croatia (Croatian, Serbian, Italian, Hungarian) and Hungary (Hungarian, German, French, Spanish, Croatian, Serbian, Italian).

**How I counted:** a question counts only if the question and all four answers are the same in both collections (capital letters, spaces and punctuation may differ), and only if EXAMS itself lists the same question in another language of that foreign exam. The rest is left out, so the real numbers can be higher.

The script writes `results/questions.csv`, which lists every question that was found: row, country in INCLUDE-2.0, country of the exam, EXAMS id. It can be used to correct the labels.

## 2. INCLUDE, first version: validation questions that are also in the test

[INCLUDE-base-44](https://huggingface.co/datasets/CohereLabs/include-base-44) (2025) has a test and a small validation part for each language. The two parts should not share questions, but in 27 of 44 languages they do. 204 of the 890 validation questions are affected, most of them in Estonian (22 of 25), Malayalam (25 of 30) and Lithuanian (20 of 25). The script writes the full list to `results/examples_in_test.csv`.

## Run it yourself

```
pip install datasets
python check_country_labels.py
python check_examples_in_test.py
```

## Who did this

I'm Devis Hila, a student from Shkodër, Albania, and this is my project. I used an AI agent, powered by Claude by Anthropic, to compare the data and help write the scripts.

Data: INCLUDE-2.0 (Romanou et al., EMNLP 2026, MIT), INCLUDE (Romanou et al., ICLR 2025, Apache 2.0) and EXAMS (Hardalov et al., EMNLP 2020, CC BY-SA 4.0). This repository has no question texts except the examples above. Code: MIT.
