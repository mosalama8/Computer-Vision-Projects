# Bubble-Sheet Exam Grader

Grade multiple-choice bubble sheets from **phone photos**: self-designed printable sheet → perspective-rectify
using 4 corner markers → adaptive threshold → locate bubbles → fill ratio per bubble → compare with an answer
key → per-student scores plus item analysis (facility, discrimination, KR-20). Sheets with multiple or
ambiguous marks are **sent to a review queue instead of being silently mis-graded**.

![annotated example](docs/example_annotated_synthetic.png)

**Contents:** [Honesty notice](#honesty-notice---read-this-first) · [Quick start](#quick-start) ·
[Dashboard](#dashboard-streamlit-ui) · [Printing & photographing](#printing-and-photographing-this-matters-more-than-any-threshold) ·
[Outputs](#what-the-tool-reports) · [Example output](#example-output-synthetic-demo-run) ·
[How it works](#how-it-works) · [Evidence](#evidence-so-far-synthetic-only) ·

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 1. print the sheet (A4, 100% scale)
python -m bubblegrader template --out my_sheet            # -> my_sheet.png + my_sheet.pdf

# 2. try the pipeline on synthetic sheets
python scripts/make_demo.py --out samples/synthetic
python -m bubblegrader grade samples/synthetic --key samples/synthetic/answer_key.csv --out output

# 3. the dashboard (UI)
streamlit run app/streamlit_app.py
```

Grade your own photos:

```bash
python -m bubblegrader grade photos/ --key my_key.csv --out output
python -m bubblegrader grade photos/ --key-string ABCDEABCDE...        # one letter per question, '-' = skip
python -m bubblegrader grade photos/ --key my_key.csv --overrides fixes.csv --out output
python -m bubblegrader grade photos/ --key my_key.csv --set grading.mark_threshold=0.5
```

**Answer key CSV** (`samples/example_key.csv`): `question,answer[,points]`. `B|C` accepts either answer, `-` ignores
the question (it is not scored and not counted in the maximum), `points` defaults to 1.

## Dashboard (Streamlit UI)

We built a web dashboard on top of the pipeline: `streamlit run app/streamlit_app.py` (opens at `localhost:8501`).

![Dashboard](docs/dashboard.png)

| tab | what you do there |
|---|---|
| **1 Grade** | upload the answer key (CSV, or type a key string) and the sheet photos, press *Grade sheets*; see counts of graded / need review / failed, the results table, and download every report as one zip |
| **2 Review** | pick a flagged sheet, see the annotated image next to the flags, choose the correct reading for each flagged question (or fix the student ID); scores update immediately; overrides can be saved and re-loaded |
| **3 Item analysis** | exam statistics (mean, median, sd, range, KR-20), a facility bar chart per question and the full per-question table |
| **Print template** | preview and download the blank answer sheet (PNG / PDF) |

The sidebar exposes the mark threshold, faint threshold, ambiguous-answer policy (tentative / zero) and wrong-answer
penalty, so thresholds can be tuned live while looking at the annotated sheets. The UI was smoke-tested headlessly
(load, grading state, review selection, override) with Streamlit's `AppTest`; it has not been user-tested.

## Printing and photographing (this matters more than any threshold)

* Print on white A4 at **100% / "actual size"** - never "fit to page". Laser or good inkjet; the black squares must be
  solid black. If you print at another scale, the tool still works (it uses the markers) but bubbles that end up
  small become harder to read.
* Fill with a dark pencil/pen. Light pencil is the #1 cause of flagged sheets.
* Photograph the whole page: **all four black squares fully visible**, page filling most of the frame, sheet flat
  on a plain, contrasting surface, even light (avoid hard shadows and glare), phone roughly overhead, in focus.
  Any rotation, including upside-down, is handled (the larger top-left square gives the orientation).
* Do not fold or write on the squares. Use JPG/PNG (convert iPhone HEIC first).

## What the tool reports

| output | content |
|---|---|
| `results.csv` | per sheet: status, student ID, score, max, percent, flag codes |
| `answers_matrix.csv` | per sheet, per question reading: letter, `-` blank, `*` multiple, `?` ambiguous |
| `item_analysis.csv` | per question: facility, discrimination, option distribution (incl. blank/multiple), flags |
| `review_queue.csv` | every sheet that is `needs_review` or `failed`, with reasons and question numbers |
| `summary.json` | counts, exam statistics (mean/median/sd/min/max, KR-20), thresholds used |
| `sheets_detail.json` | everything per sheet incl. fill ratios and registration diagnostics |
| `annotated/*.png` | rectified sheet with the grading drawn on it |

Sheet status: `graded` (no review-level flags), `needs_review` (a person should look), `failed` (could not be read -
no score is produced).

### Per-question decision rules (`grading:` in the config)

| situation | status | scoring |
|---|---|---|
| exactly one bubble >= `mark_threshold` (0.45), no competing mark | `answered` | normal |
| one mark plus a second partial mark (>= `faint_threshold` 0.20 and > 60% of the first) | `ambiguous` | tentative (default) or 0 - **flagged** |
| only a faint mark (0.20 - 0.45) | `ambiguous` | tentative or 0 - **flagged** |
| two or more bubbles >= `mark_threshold` | `multiple` | 0 - **flagged** |
| nothing >= 0.20 | `blank` | 0 |

Other review triggers: unreadable/empty/duplicate student ID, more than half the sheet blank, too few printed
bubbles located (`weak_alignment`), markers not found (`failed`). Low photo resolution and a shifted bubble grid
raise warnings.

### Item analysis

* **Facility** = share of sheets answering correctly (blank/multiple count as not correct).
* **Discrimination** = facility in the top 27% minus the bottom 27% (by number correct). Only computed with >= 10 sheets.
* Flags: `very_hard` (< 0.2), `very_easy` (> 0.9), `poor_discrimination` (< 0.1), `check_key` (most students chose
  the same non-keyed option - maybe the key is wrong).
* **KR-20** reliability, treating every question as equal weight. With 10-20 sheets all of these are noisy; they are
  prompts to look at a question, not verdicts.
* Statistics include the *tentative* scores of sheets still awaiting review.

### Manual review workflow

Open `review_queue.csv` (or the **Review** tab in the UI, which shows the annotated sheet next to a correction
form). Corrections are saved as `overrides.csv` (`file,question,answer`; question `ID` sets the student ID; answer `-`
means blank) and re-applied with `--overrides`. Overridden questions are scored as clean answers and stop raising flags.

## Example output (synthetic demo run)

Produced by `python scripts/make_demo.py` (seed 7): 12 **synthetic** sheets with a deliberately duplicated student ID,
random student ability, and a few faint / double / erased marks. These tables show the *format* of the outputs.
They are not real exam data. (Student IDs are shown as the 8-digit strings they are in the CSV.)

**`results.csv`** (max score 40)

| file | status | student_id | score | percent | review flags | flag codes |
|:--|:--|:--|--:|--:|--:|:--|
| sheet_001.jpg | needs_review | 04394200 | 15 | 37.5 | 4 | ambiguous_mark; multiple_marks x2; duplicate_id |
| sheet_002.jpg | needs_review | 04394200 | 23 | 57.5 | 5 | ambiguous_mark; multiple_marks x3; duplicate_id |
| sheet_003.jpg | needs_review | 16021202 | 29 | 72.5 | 2 | ambiguous_mark; multiple_marks |
| sheet_004.jpg | graded | 21530867 | 19 | 47.5 | 0 | |
| sheet_005.jpg | needs_review | 14155754 | 34 | 85.0 | 1 | multiple_marks |
| sheet_006.jpg | graded | 84508728 | 34 | 85.0 | 0 | |
| sheet_007.jpg | needs_review | 85744919 | 34 | 85.0 | 1 | multiple_marks |
| sheet_008.jpg | graded | 11471343 | 26 | 65.0 | 0 | |
| sheet_009.jpg | needs_review | 03568027 | 31 | 77.5 | 2 | ambiguous_mark; multiple_marks |
| sheet_010.jpg | needs_review | 44475864 | 31 | 77.5 | 2 | ambiguous_mark x2 |
| sheet_011.jpg | needs_review | 61253956 | 30 | 75.0 | 1 | ambiguous_mark |
| sheet_012.jpg | needs_review | 51488882 | 26 | 65.0 | 1 | multiple_marks |

9 of 12 sheets are in the review queue - because this demo is *seeded* with problem marks (about 3% faint, 3% double,
4% erased), not because 75% of real sheets will need review.

**`review_queue.csv`**

| file | reasons | questions to check |
|:--|:--|:--|
| sheet_001.jpg | ambiguous_mark; duplicate_id; multiple_marks | 3, 19, 33 |
| sheet_002.jpg | ambiguous_mark; duplicate_id; multiple_marks | 7, 11, 31, 39 |
| sheet_003.jpg | ambiguous_mark; multiple_marks | 17, 21 |
| sheet_005.jpg | multiple_marks | 6 |
| sheet_007.jpg | multiple_marks | 19 |
| sheet_009.jpg | ambiguous_mark; multiple_marks | 27, 29 |
| sheet_010.jpg | ambiguous_mark | 1, 30 |
| sheet_011.jpg | ambiguous_mark | 9 |
| sheet_012.jpg | multiple_marks | 2 |

**`item_analysis.csv`** (first rows) and flagged questions

| Q | key | facility | discrimination | blank | multiple | ambiguous | flags |
|--:|:--|--:|--:|--:|--:|--:|:--|
| 1 | E | 0.667 | 0.667 | 0 | 0 | 1 | |
| 2 | D | 0.750 | 0.667 | 0 | 1 | 0 | |
| 3 | D | 0.750 | 0.000 | 0 | 0 | 1 | poor_discrimination |
| 4 | E | 0.750 | 0.667 | 0 | 0 | 0 | |
| 5 | C | 0.833 | 0.333 | 1 | 0 | 0 | |
| 6 | D | 0.500 | -0.333 | 0 | 1 | 0 | poor_discrimination |

Flagged in the full table: 11 questions `poor_discrimination` (Q3, 6, 10, 16, 24, 25, 30, 32, 33, 36, 38) and Q40 `very_easy`
(facility 0.917). With only 12 sheets (3 per upper/lower group) discrimination is very noisy - treat these as prompts, not verdicts.

**`summary.json` -> exam:** n = 12, mean 27.67, median 29.5, sd 6.12, min 15, max 34, KR-20 0.786.

## How it works

1. **Rectify** (`rectify.py`): adaptive-threshold the photo, keep square-like blobs (extent, solidity, aspect, size),
   then choose the best 4-subset that forms a convex, roughly rectangular quad with one larger marker (top-left).
   Several candidate quads are tried and the one whose printed bubbles line up best is kept. A homography maps the
   page to a canonical 150-dpi image.
2. **Locate bubbles** (`bubbles.py`): adaptive threshold (window = 3x bubble diameter), find printed bubble contours, take
   the median offset to the expected layout, then snap each bubble to the contour actually seen.
3. **Fill ratio**: fraction of ink pixels inside the inner 62% of each bubble's radius (so the printed ring is excluded).
4. **Decide / score** (`grade.py`, pure functions), **item analysis** (`analysis.py`), **reports** (`reports.py`).

The sheet layout is a single set of millimetre values (`layout:` in the config) used both to print and to grade;
`validate_layout` rejects layouts that cannot fit.

## Evidence so far 

`python scripts/synthetic_benchmark.py --n 40` generates sheets with known answers (random student ability, plus
deliberate faint marks, double marks, erased-and-remarked answers, blanks), simulates a camera, grades them and
compares with the truth. Run on 2026-12-20, 40 sheets per level, random orientation 0/90/180/270:

| level | sheets | failed to register | questions read | read correctly, unflagged | flagged for review | **silent errors** | IDs exactly right |
|---|---|---|---|---|---|---|---|
| clean | 40 | 0 | 1600 | 1561 | 39 | **0** | 40/40 |
| moderate (+-8 deg, mild perspective, gradient, noise) | 40 | 0 | 1600 | 1556 | 44 | **0** | 40/40 |
| hard (+-15 deg, strong perspective, shadow, heavy noise/blur) | 40 | **9** | 1240 | 1204 | 36 | **0** | 31/31 |

How to read this: "flagged" includes questions the generator deliberately made faint/double-marked. A *silent
error* is a wrong reading that was **not** flagged. Zero silent errors on 4,440 simulated questions is a statement
about this generator, **not** about real pencil marks, real paper, real lighting or real phone cameras. On the
"hard" level 9 of 40 photos could not be registered (the tool reports failure instead of guessing) - that is a real
weakness under strong keystone distortion plus shadow; retake such photos flatter.

Unit/integration tests (`python -m pytest`, 59 tests, ~20 s) check the decision rules, key parsing, layout validation,
rectification incl. all four orientations, failure behaviour, item-analysis values, overrides, duplicate IDs and the CLI.


## Layout

```
bubblegrader/   config, layout, template, rectify, bubbles, grade, key, analysis, overrides, reports,
                annotate, pipeline, synthetic, cli
app/            Streamlit UI          scripts/   make_demo, evaluate, synthetic_benchmark
config/         default.yaml          samples/   example_key.csv, example_overrides.csv
tests/          pytest suite          docs/      README images (synthetic)
```

## License
MIT.
