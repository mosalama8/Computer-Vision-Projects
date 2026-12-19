# Egyptian Coin Counter

Detect, classify, count and total coins in an overhead photo using classical computer vision
(OpenCV `HoughCircles` + a reference object for scale). No neural network, no training
data required - just a few photos of your own coins to measure their sizes.

> **Honesty notice.** The code ships with **no built-in Egyptian coin dimensions**. Everything
> real-world (coin diameters, tolerances, reference size) is *configuration*. `config/my_coins.yaml`
> holds values measured from the owner's own photos - **one** photo with a ruler (15 coins) - so
> treat them as a starting point, not a specification. Automated tests use **synthetic images drawn
> by code** with made-up denominations. **No accuracy figure is claimed**; see
> [Status of each claim](#status-of-each-claim) and [What real photos showed](#what-real-photos-showed).

![Synthetic demo output](docs/demo_synthetic_annotated.png)

*Illustrative only: output on the SYNTHETIC demo image (`samples/demo_synthetic.png`) using
the made-up `config/demo.yaml` denominations. Not generated from real coins.*

![Real photo output](docs/my_photo_annotated.png)

*Generated from the owner's real ruler photo (`data/validation/ruler_photo_1.jpg`) with
`config/my_coins.yaml`. **Not an accuracy test**: the coin sizes in that config were measured from
this same photo. `*` = identified by appearance only; low-confidence values reflect camera tilt.*

---

## Features

* Streamlit web UI (upload -> original vs. annotated image, per-coin table, totals, calibration
  details, JSON/CSV/PNG downloads) **and** a CLI for batch use.
* Modular pipeline: validate -> preprocess (Gaussian blur, optional CLAHE/median) -> `HoughCircles`
  -> optional edge-fit radius refinement -> reference-object calibration -> diameter binning ->
  counts, subtotals, grand total.
* Four calibration modes: **ruler** (reads the mm tick spacing automatically), **rectangle**
  (e.g. bank card), **circle** (round reference of known diameter), **manual** (fixed px/mm).
* **False-circle rejection** (circles without a real edge, e.g. printing or gaps between coins)
  and **bimetallic outer-ring completion** (Hough often locks onto a 1-pound-style coin's inner disc).
* Optional **appearance check** (gold / silver / bimetal / holed) so that coins whose sizes overlap
  can still be told apart.
* Per-coin status + confidence; explicit **ambiguous / unclassified / uncalibrated** states.
  Unclassified coins are *never* silently added to the total; the UI marks incomplete totals.
* Warnings for blur, overlap, coins on the image border, ambiguous sizes, failed or ambiguous
  calibration, too many/no circles.
* Everything tunable in YAML (denominations, reference size, thresholds) or from the UI sidebar
  / `--set key=value` - no source edits needed. Unknown config keys are rejected (typo guard).
* Optional, clearly-labelled *experimental* colour tie-break for coins with near-identical size.
* 84 automated tests on synthetic data; `scripts/validate.py` to score *your* photos.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # add requirements-dev.txt for tests

# 1) Try it with the synthetic demo (no real coins involved)
python scripts/make_demo_image.py
python -m coincounter.cli samples/demo_synthetic.png --config config/demo.yaml
streamlit run app/streamlit_app.py                      # choose "demo.yaml" in the sidebar

# 1b) The owner's real ruler photo with the config measured from it
python -m coincounter.cli data/validation/ruler_photo_1.jpg --config config/my_coins.yaml

# 2) Run the tests
pip install -r requirements-dev.txt && pytest
```

Python 3.10+ is recommended (developed and tested on 3.13 with OpenCV 5.0 and Streamlit 1.68).

## Using it on your real coins - the 4-step workflow

The shipped `config/default.yaml` has **no denominations and no reference size**, on purpose.

1. **Choose a reference object** (see [Reference object requirements](#reference-object-requirements))
   and put its real size in the config (`reference.rectangle.width_mm/height_mm`) or in the UI sidebar.
2. **Run on a photo as-is.** With no denominations configured the tool still detects coins and
   prints each coin's **measured diameter in mm** - useful to see what you are dealing with.
3. **Add denominations and measure them** (next section).
4. **Validate** on a handful of photos you counted by hand (`scripts/validate.py`).

### Adding denominations

Edit `config/default.yaml` (or copy it to `config/my.yaml`) and list the coins you have:

```yaml
denominations:
  - id: coin_a            # short unique key; also the folder name for reference photos
    label: "25 piastres"  # what you want to see in the UI
    value: 0.25           # face value in the MAIN currency unit (pounds)
    diameter_mm: null     # leave null until measured
    tolerance_mm: null    # optional; falls back to classify.tolerance_mm_default
```

You can also edit the denominations table directly in the UI sidebar and download the result
as YAML.

**Measure diameters from your own photos** (recommended over copying spec-sheet numbers):

```
data/reference_coins/coin_a/photo1.jpg   # only coin_a coins + reference object, several per photo
data/reference_coins/coin_a/photo2.jpg
data/reference_coins/coin_b/photo1.jpg
```

```bash
python scripts/calibrate_denominations.py --config config/my.yaml \
    --dir data/reference_coins --write config/denominations.measured.yaml
# then add to config/my.yaml:   denominations_file: denominations.measured.yaml
```

It prints n / median / std / min / max per denomination, suggests a tolerance (3 x std, min
0.3 mm - *a suggestion, review it*), and **warns if two denominations' tolerance windows
overlap** (radius alone cannot separate those). It needs >= 5 usable coins per denomination
to write a value; coins that overlap or touch the border are skipped.

*Why measure instead of using official/caliper diameters?* The pipeline measures the outer edge
it *sees* (rim, shadow, edge-fit offset). Diameters measured by the same pipeline on photos taken
the same way cancel those biases. On the synthetic demo, coins drawn at 20/25/30 mm are measured at
about 20.8/25.8/30.8 mm - a constant offset - which is exactly why `config/demo.yaml` uses the
measured numbers.

### Reference object requirements

| Mode | Use when | Config |
|---|---|---|
| `ruler` | a ruler/scale bar with visible regular graduations (needs no known length; only the tick spacing, usually 1 mm) | `reference.ruler.tick_mm` |
| `rectangle` | flat rectangular object of known size (bank card, ID card, printed rectangle) | `reference.rectangle.width_mm/height_mm` |
| `circle` | a round object of known diameter, picked as the `largest`/`smallest`/`leftmost`... circle | `reference.circle.diameter_mm`, `selector` |
| `manual` | camera is fixed (tripod, same height every time) | `reference.manual_px_per_mm` |

Requirements for `ruler`: fully visible, flat on the same plane as the coins, in focus (graduations
must be visible), at least 5x longer than wide, not touching coins, and the only long thin object in
frame. The scale is the FFT-estimated tick period, checked in three sections along the ruler; if the
sections differ by more than 3 % the tool warns that the camera is tilted (and refuses above 25 %,
which usually means mm and cm marks were confused).

Requirements for `rectangle` (the default mode):

* Real dimensions known and entered (the UI has an optional preset for the ISO/IEC 7810 ID-1
  bank-card size, 85.60 x 53.98 mm - a published standard; use it only if your object really is one).
* Entire object visible, lying flat on the same plane as the coins, contrasting with the background,
  not touching coins, and **the only rectangle of that shape in the frame**
  (otherwise: "ambiguous calibration" error).
* Camera roughly parallel to the table. The tool compares scale from the long vs. short side and
  warns if they differ by >3 % (tilt / wrong dimensions).
* A thicker object than the coins (a book, a thick card) sits at a different height and changes
  the apparent scale; keep the reference as flat as the coins.

For `circle` mode, the reference is chosen by rule, not by recognition: *"largest"* means the
largest detected circle in the image. A warning appears when another circle is within 5 % of its size.

## Expected input photos

Overhead, coins spread apart on a plain matte background, diffuse light, in focus, reference object
in frame, at least ~400 px on the short side (2000+ px recommended). EXIF rotation is applied.
HEIC photos must be converted to JPEG/PNG first.

## Methodology

1. **Load/validate** - decode, reject unreadable/tiny/blank images; warn on likely blur (Laplacian
   variance heuristic; *threshold not validated*).
2. **Preprocess** - grayscale, optional downscale (detection only; measurements stay in
   original-pixel units), optional CLAHE / median, Gaussian blur.
3. **Detect** - `cv2.HoughCircles` (gradient method; radius limits as a fraction of the image's short
   side, so they are resolution-independent; `min_dist` derived from the minimum radius).
4a. **Reject false circles** - a circle must have a real edge along >= 70 % of its rim
   (`hough.min_edge_support`). **Complete bimetallic coins** - if a complete edge ring exists
   1.3-1.56x further out (`hough.ring_*`), the circle moves to it, and a narrow refinement window
   stops it snapping back to the inner disc. Both were tuned on 4 real photos only.
4. **Refine (optional, on by default)** - for each circle, find the strongest radial edge along 72 rays
   and fit a circle (Kasa least squares, one outlier-trim pass). Falls back to the raw Hough circle if
   the fit is unconvincing. On synthetic images raw Hough radii scatter by roughly +/-3 px while the
   refined ones are far more consistent; *whether this holds on real photos is untested* - compare
   with `--set hough.refine_radius=false` using `scripts/validate.py`.
5. **Calibrate** - find the reference (contours from Canny + Otsu masks, filtered by area,
   rectangularity and aspect ratio) -> px/mm. Circles lying on the reference (e.g. printed logos)
   are ignored.
6. **Classify** - diameter_mm = 2r / (px/mm); nearest denomination within its tolerance wins.
   *Confidence* = `fit x separation`, where fit = 1 - |error|/tolerance and separation = how far
   the 2nd-best candidate is relative to `ambiguity_margin_mm`. It is a heuristic score, **not a
   probability**. Overlapping / border-touching coins get a confidence penalty.
7. **Summarise** - exact decimal arithmetic (no float drift), counts, subtotals, grand total,
   plus a `total_is_complete` flag that is false if anything is unclassified, ambiguous or uncalibrated.

### Key design choices

* **Classical CV, no ML** - the task is geometric, fits a two-week solo scope, needs no training
  data, and every decision is explainable. Colour/texture cues are optional because they are fragile.
* **Streamlit** for the UI - one dependency, upload widget and tables included, easy to demo.
* **YAML config + dataclasses** - validated, typo-safe, overridable from CLI/UI.
* **`opencv-python-headless`** - no GUI libs needed; works on servers/CI.
* **Fail visibly** - problems are `Issue` objects shown in the UI/CLI, not log lines.

### Appearance check (experimental, off by default: `classify.use_appearance`)

Each denomination may declare `appearance: gold | silver | bimetal | holed`; the size match then runs
only within that group. Rules (all scene-relative because absolute saturation differed ~2x between a
cool-lit and a warm-lit photo):

* **holed** - the coin centre has the colour of the paper (Lab distance < 14).
* **bimetal** - rim saturation / centre saturation < 0.5 (silver rim, coloured centre).
* **gold** vs **silver** - centre saturation compared with the most saturated coins in the *same photo*.

Known limits: needs at least one gold-coloured coin in the photo as colour reference (a silver-only
photo under warm light will be mislabelled); glare breaks it; unvalidated beyond ~4 photos.
A denomination with an `appearance` but no `diameter_mm` is identified by appearance alone and
flagged (`*`).

### Optional colour check (experimental, off by default)

If two denominations have nearly the same diameter, `classify.use_color: true` can break the tie
using median HSV in the coin's inner annulus. Record profiles with
`scripts/calibrate_denominations.py --record-color` (needs >= 5 coins). It is **unvalidated** - lighting,
camera white balance and coin wear change colour dramatically. Coins separated this way are labelled
"by colour", confidence-capped at 0.6, and always raise a warning. Treat it as a hint.

## Status of each claim

| Category | What |
|---|---|
| **Verified (by automated tests, synthetic images)** | Pipeline logic: calibration recovers the drawn scale within 2 % for any card rotation and at 2x resolution; coins are counted and binned correctly when sizes are well separated; reference card not counted; overlap/ambiguous/out-of-tolerance/no-reference/bad-file cases produce the documented warnings and errors; exact total arithmetic; calibrate/validate scripts; UI renders, handles uploads and errors. |
| **Observed on 4 real photos (small sample)** | See [What real photos showed](#what-real-photos-showed). |
| **Configurable assumptions** | Reference-object tick spacing/size; denomination diameters/tolerances/appearance; Hough sensitivity and radius range; edge-support and ring thresholds; appearance thresholds. |
| **Not validated** | Accuracy on unseen photos; shadow/glare robustness; behaviour under other lighting, other phones, other coin sets. **No accuracy figure is claimed.** |

## What real photos showed

Four phone photos of the owner's coins (the owner supplied the denomination labels):

* **Detection:** with the plain Hough settings one photo found exactly the 24 visible coins; two others
  produced 2-5 extra circles in the gaps between coins, and the ruler photo produced one on the ruler
  printing. The edge-support filter removed all of them (rim support 0.4-0.62 vs 1.0 for real coins)
  while keeping a glare-washed coin. Thresholds were chosen from these same photos.
* **Bimetallic coins:** in the ruler photo one 1-pound-style coin was measured at 18.2 mm (inner gold
  disc) instead of ~26-27 mm. Outer-ring completion fixed it (its outer ring scored 1.0; every other
  circle scored <= 0.62).
* **Sizes (ruler photo, 15 coins, scale 4.19-4.22 px/mm):** 1-pound-style 25.2-27.5 mm (n=8, std 0.7),
  50-piastre-style 23.5-25.5 mm (n=4, std 0.8), 25-piastre-style 20.2-21.3 mm (n=3, std 0.5). The
  1-pound and 50-piastre ranges **overlap**, so size alone cannot separate them.
* **Relative sizes agree across all four photos** (ratio to 1-pound-style, medians): 50 p 0.91-0.96,
  25 p 0.80-0.88, 10 p (holed) 0.97-1.01. So the holed 10-piastre coin is almost the size of the
  1-pound coin and only appearance separates them.
* **Camera tilt is real:** the ruler's tick spacing changed from 4.04 to 4.46 px/mm along its length
  (10 %). One fixed scale therefore gives roughly +/-5 % size error depending on where a coin sits.
  Correcting with a fitted scale gradient helped some groups and hurt others (n too small), so it is
  **not** implemented - shoot straight down instead.
* **Appearance check:** correct on all 15 labelled coins in the ruler photo, and gave the same
  composition (9 bimetal, 10 gold, 3 silver, 2 holed) in each of three further photos of the same
  coins under warmer light - but those three have no ground-truth labels or scale, so this is
  consistency, not proof. Absolute colour thresholds failed on the warm-lit photos, which is why the
  rules are scene-relative.
* **Ruler photo end-to-end:** 15/15 coins classified, total 10.75 EGP matching the hand count - but the
  diameters in `config/my_coins.yaml` came from this same photo, so this is a sanity check, **not**
  an accuracy measurement.

## Limitations and known failure cases

* Only **one** real photo has a scale, so every real-world size is from n <= 8 coins per denomination.
  10 piastres has no measured diameter (identified by appearance only).
* **Camera tilt** changes scale across the frame (10 % seen); the tool warns but does not correct.
* The appearance check relies on a gold-coloured coin being present for reference and on even lighting.
* Needs coins **separated** from each other; touching/overlapping coins are flagged but not split.
* Size-only classification cannot separate denominations whose diameters differ by less than your
  measurement noise (about +/-0.3-0.6 mm is plausible; measure your own with the calibrate script).
* Perspective: tilted cameras distort scale and make circles elliptical; the tool can only warn.
* Reference and coins must lie in one plane; thick references bias the scale.
* Shiny coins, harsh shadows, textured cloth/wood, or busy backgrounds create false circles or
  poorly-defined edges. Use a plain matte background and diffuse light.
* Foreign or unlisted coins appear as "unclassified" (excluded from totals) - or, if their size
  falls in a listed window, are misclassified. Radius alone cannot know.
* Two reference-like rectangles (phone, notebook) in frame -> calibration is refused as ambiguous.
* Not tested: wet/dirty/heavily worn coins, very large (>100 coins) scenes, non-overhead photos.

## Troubleshooting

| Symptom | Try |
|---|---|
| "Rectangular reference ... width_mm/height_mm are not set" | Enter the reference size in config or the UI sidebar. |
| "No rectangle found" | Whole object visible & flat? Contrasts with background? Loosen `reference.rectangle.aspect_tolerance`; shoot from straight above; or use `circle`/`manual` mode. |
| "N rectangles match the reference's shape" | Remove other rectangular objects from the frame. |
| No coins / few coins detected | Lower `hough.param2` (e.g. 30 -> 20); widen `min_radius_frac`/`max_radius_frac` to bracket coin radius (coin radius / image short side); improve focus/lighting. |
| Many false circles | Raise `hough.param2`; narrow radius range; plainer background; try `preprocess.median_kernel: 5` or `use_clahe`. |
| Coins found but all "unclassified" | Diameters/tolerances don't match what the pipeline measures. Re-run `calibrate_denominations.py` on photos taken the same way; check the scale (px/mm) is sane. |
| Many "ambiguous" | Two denominations too close in size - tighten tolerances only if justified by measured std; otherwise consider the colour check or separate sorting. |
| "No ruler found" | Whole ruler visible and flat? Long thin object at least 5x longer than wide; avoid other long objects. Lower `reference.ruler.min_rectangularity` for translucent rulers. |
| "scale varies by N % along the ruler" | Camera tilted. Hold the phone parallel to the table. |
| Many coins labelled by the wrong appearance | Lighting is uneven/warm or glare on coins; check the "appearance" column in the per-coin table; re-shoot or turn `use_appearance` off. |
| Real coin dropped as "weak edge support" | Lower `hough.min_edge_support` (e.g. 0.5) or `hough.edge_grad_min`. |
| Scale differs between long/short side | Camera tilt, bent reference, or wrong dimensions entered. |
| HEIC upload fails | Convert to JPEG/PNG. |
| Reference card's logo counted as a coin | Normally excluded automatically; if calibration failed, fix that first. |

## Repository layout

```
egyptian-coin-counter/
├── README.md
├── .gitignore
├── requirements.txt / requirements-dev.txt / pytest.ini
├── config/
│   ├── default.yaml            # real-use config: NO invented coin specs
│   ├── my_coins.yaml           # measured from the owner's photos (see its header)
│   └── demo.yaml               # synthetic demo only
├── coincounter/
│   ├── models.py               # dataclasses + exceptions
│   ├── config.py               # config dataclasses, validation, overrides
│   ├── imageio.py              # load + validate
│   ├── preprocess.py           # grayscale / blur / CLAHE
│   ├── detect.py               # HoughCircles + edge-fit refinement
│   ├── calibration.py          # rectangle / circle / manual scale
│   ├── classify.py             # diameter binning, confidence, optional colour/appearance
│   ├── appearance.py           # gold / silver / bimetal / holed
│   ├── summary.py              # counts, subtotals, total, exports
│   ├── pipeline.py             # orchestration + issue generation
│   ├── annotate.py             # drawing
│   ├── synthetic.py            # synthetic scenes (tests/demo only)
│   └── cli.py
├── app/streamlit_app.py
├── scripts/                    # make_demo_image / calibrate_denominations / validate
├── tests/                      # pytest (synthetic data)
├── data/                       # YOUR photos + ground truth (see data/README.md)
├── samples/ , docs/            # synthetic demo image + output
```

## CLI reference

```bash
python -m coincounter.cli photo1.jpg photo2.jpg --config config/my.yaml --out outputs/ \
    --set hough.param2=25 --set reference.rectangle.aspect_tolerance=0.12
```
Writes `<name>_annotated.png`, `<name>_result.json`, `<name>_coins.csv`; exit code 0 = ran,
1 = an image failed, 2 = config error.

## Validating on your photos

1. Photograph 10-30 varied scenes; count them by hand.
2. Copy `data/validation/ground_truth_template.csv` to `ground_truth.csv`
   (columns `filename, expected_total, count_<id>...`; blanks allowed).
3. `python scripts/validate.py --images data/validation --truth data/validation/ground_truth.csv --config config/my.yaml`
4. Compare settings, e.g. `--set hough.refine_radius=false`. Report only what you measured, on
   photos not used for calibrating the diameters.

## License

No license file is included; add one (e.g. MIT) before publishing if you want others to reuse it.
