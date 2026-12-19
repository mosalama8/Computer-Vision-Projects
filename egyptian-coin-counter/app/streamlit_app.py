"""Streamlit front-end:   streamlit run app/streamlit_app.py

All settings shown in the sidebar are *overrides on top of a YAML config*; nothing
here needs source changes.  Changes made in the sidebar are not written back to the
YAML file - use the "Download effective config" button to keep them.
"""
from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coincounter.annotate import annotate  # noqa: E402
from coincounter.config import REFERENCE_PRESETS, Config, load_config_dict  # noqa: E402
from coincounter.imageio import load_image  # noqa: E402
from coincounter.models import CoinCounterError  # noqa: E402
from coincounter.pipeline import CoinPipeline  # noqa: E402
from coincounter.summary import coin_rows  # noqa: E402

st.set_page_config(page_title="Egyptian Coin Counter", page_icon="🪙", layout="wide")

STATUS_TEXT = {
    "classified": "✅ classified",
    "classified_by_color": "🟠 by colour (unvalidated)",
    "classified_by_appearance": "🟠 by appearance only",
    "ambiguous": "🟠 ambiguous",
    "unclassified": "❌ unclassified",
    "uncalibrated": "❌ no scale",
}


# --------------------------------------------------------------------------- #
# Sidebar: config
# --------------------------------------------------------------------------- #
def sidebar_config() -> Config | None:
    st.sidebar.header("Settings")
    configs = sorted(p.name for p in (ROOT / "config").glob("*.yaml"))
    chosen = st.sidebar.selectbox(
        "Base config file", configs,
        index=configs.index("default.yaml") if "default.yaml" in configs else 0,
        help="config/demo.yaml is for the synthetic demo image only.",
    )
    try:
        data = load_config_dict(ROOT / "config" / chosen)
        base = Config.from_dict(data)
    except CoinCounterError as exc:
        st.sidebar.error(f"Config error: {exc}")
        return None

    d = base.to_dict()

    with st.sidebar.expander("📐 Reference object / calibration", expanded=True):
        modes = ["rectangle", "ruler", "circle", "manual"]
        mode = st.radio("Mode", modes, index=modes.index(base.reference.mode), horizontal=True)
        d["reference"]["mode"] = mode
        if mode == "rectangle":
            preset = st.selectbox("Preset (optional)", ["(custom)"] + list(REFERENCE_PRESETS))
            w0, h0 = base.reference.rectangle.width_mm, base.reference.rectangle.height_mm
            if preset != "(custom)":
                w0, h0 = REFERENCE_PRESETS[preset]["width_mm"], REFERENCE_PRESETS[preset]["height_mm"]
            c1, c2 = st.columns(2)
            w = c1.number_input("Width mm", min_value=0.0, value=float(w0 or 0.0), step=0.01, format="%.2f")
            h = c2.number_input("Height mm", min_value=0.0, value=float(h0 or 0.0), step=0.01, format="%.2f")
            d["reference"]["rectangle"]["width_mm"] = w or None
            d["reference"]["rectangle"]["height_mm"] = h or None
            d["reference"]["rectangle"]["aspect_tolerance"] = st.slider(
                "Aspect-ratio tolerance", 0.01, 0.25, float(base.reference.rectangle.aspect_tolerance), 0.01)
        elif mode == "ruler":
            d["reference"]["ruler"]["tick_mm"] = st.number_input(
                "Finest tick spacing (mm)", 0.1, 10.0, float(base.reference.ruler.tick_mm), 0.1)
            st.caption("Put a ruler with visible graduations fully in frame, flat on the table, "
                       "not touching coins. The scale is read from the tick spacing.")
        elif mode == "circle":
            dia = st.number_input("Reference diameter mm", min_value=0.0,
                                  value=float(base.reference.circle.diameter_mm or 0.0), step=0.01, format="%.2f")
            d["reference"]["circle"]["diameter_mm"] = dia or None
            sel = ["largest", "smallest", "leftmost", "rightmost", "topmost", "bottommost"]
            d["reference"]["circle"]["selector"] = st.selectbox(
                "Which detected circle is the reference?", sel, index=sel.index(base.reference.circle.selector))
        else:
            v = st.number_input("Pixels per mm", min_value=0.0,
                                value=float(base.reference.manual_px_per_mm or 0.0), step=0.01, format="%.3f")
            d["reference"]["manual_px_per_mm"] = v or None
            st.caption("Only valid if camera, zoom and distance never change.")

    with st.sidebar.expander("🔍 Detection (HoughCircles)"):
        hc = d["hough"]
        hc["param2"] = st.slider("param2 - sensitivity (lower = more circles)", 5.0, 100.0, float(base.hough.param2), 1.0)
        hc["param1"] = st.slider("param1 - Canny high threshold", 20.0, 300.0, float(base.hough.param1), 5.0)
        hc["dp"] = st.slider("dp", 1.0, 3.0, float(base.hough.dp), 0.1)
        lo, hi = st.slider("Radius range (fraction of short side)", 0.005, 0.30,
                           (float(base.hough.min_radius_frac), float(base.hough.max_radius_frac)), 0.005)
        hc["min_radius_frac"], hc["max_radius_frac"] = lo, max(hi, lo + 0.005)
        hc["refine_radius"] = st.checkbox("Refine radii by edge fit (unvalidated)", base.hough.refine_radius)
        pp = d["preprocess"]
        pp["blur_kernel"] = int(st.select_slider("Gaussian blur kernel", [3, 5, 7, 9, 11, 13, 15],
                                                 value=base.preprocess.blur_kernel
                                                 if base.preprocess.blur_kernel in (3, 5, 7, 9, 11, 13, 15) else 9))
        pp["use_clahe"] = st.checkbox("CLAHE contrast equalisation", base.preprocess.use_clahe)

    with st.sidebar.expander("🧮 Classification"):
        cc = d["classify"]
        cc["tolerance_mm_default"] = st.number_input("Default tolerance ± mm", 0.05, 5.0,
                                                     float(base.classify.tolerance_mm_default), 0.05)
        cc["ambiguity_margin_mm"] = st.number_input("Ambiguity margin mm", 0.05, 5.0,
                                                    float(base.classify.ambiguity_margin_mm), 0.05)
        cc["count_ambiguous"] = st.checkbox("Count ambiguous coins in totals", base.classify.count_ambiguous)
        cc["use_color"] = st.checkbox("Colour tie-break (experimental, unvalidated)", base.classify.use_color)
        cc["use_appearance"] = st.checkbox(
            "Appearance check: gold / silver / bimetal / holed (experimental)",
            base.classify.use_appearance,
            help="Needs an 'appearance' value on each denomination. Thresholds were set from a few photos only.")

    with st.sidebar.expander("🪙 Denominations", expanded=not base.denominations):
        st.caption("Edit, add or remove rows. Leave diameter empty until measured. "
                   "Values are in the main currency unit (0.25 = 25 piastres).")
        df = pd.DataFrame(
            [{"id": x.id, "label": x.label, "value": x.value, "diameter_mm": x.diameter_mm,
              "tolerance_mm": x.tolerance_mm, "appearance": x.appearance, "enabled": x.enabled}
             for x in base.denominations],
            columns=["id", "label", "value", "diameter_mm", "tolerance_mm", "appearance", "enabled"],
        )
        edited = st.data_editor(
            df, num_rows="dynamic", width="stretch", hide_index=True,
            column_config={
                "value": st.column_config.NumberColumn(format="%.2f"),
                "diameter_mm": st.column_config.NumberColumn(format="%.2f"),
                "tolerance_mm": st.column_config.NumberColumn(format="%.2f"),
                "appearance": st.column_config.SelectboxColumn(options=["gold", "silver", "bimetal", "holed"]),
                "enabled": st.column_config.CheckboxColumn(default=True),
            },
        )
        keep_color = {x.id: x.color_hsv for x in base.denominations}
        dens = []
        for rec in edited.to_dict("records"):
            if not rec.get("id") or (isinstance(rec["id"], float) and math.isnan(rec["id"])):
                continue
            dens.append({
                "id": str(rec["id"]), "label": str(rec.get("label") or rec["id"]),
                "value": float(rec.get("value") or 0.0),
                "diameter_mm": _nn(rec.get("diameter_mm")), "tolerance_mm": _nn(rec.get("tolerance_mm")),
                "enabled": bool(rec.get("enabled", True)), "color_hsv": keep_color.get(str(rec["id"])),
                "appearance": rec.get("appearance") if isinstance(rec.get("appearance"), str) else None,
            })
        d["denominations"] = dens

    try:
        cfg = Config.from_dict(d)
    except CoinCounterError as exc:
        st.sidebar.error(f"Invalid settings: {exc}")
        return None

    st.sidebar.download_button("⬇ Download effective config (YAML)",
                               yaml.safe_dump(cfg.to_dict(), sort_keys=False), "my_config.yaml")
    return cfg


def _nn(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Detecting coins…")
def run_pipeline(file_bytes: bytes, cfg_json: str, name: str):
    cfg = Config.from_dict(json.loads(cfg_json))
    img = load_image(file_bytes)
    result = CoinPipeline(cfg).process(img, source=name)
    annotated = annotate(img, result)
    return img, annotated, result


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.title("🪙 Egyptian Coin Counter")
    st.caption("Detects coins with Hough circles, scales them using a reference object of known "
               "size, bins by diameter, and totals the result. Uncertain results are flagged, "
               "never hidden.")

    cfg = sidebar_config()
    upload = st.file_uploader("Upload an overhead photo (JPEG / PNG / WebP / BMP / TIFF)",
                              type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"])
    if cfg is None:
        st.error("Fix the settings error in the sidebar to continue.")
        return
    if upload is None:
        st.info("Place coins apart on a plain background with the reference object in frame, "
                "photograph from directly above, then upload. Synthetic demo: run "
                "`python scripts/make_demo_image.py` and pick **demo.yaml** as the base config.")
        return

    try:
        img, annotated, res = run_pipeline(upload.getvalue(), json.dumps(cfg.to_dict()), upload.name)
    except CoinCounterError as exc:
        st.error(f"**Cannot process this image.** {exc}")
        return

    for issue in res.issues:
        {"error": st.error, "warning": st.warning}.get(issue.severity, st.info)(issue.message)

    s, cal = res.summary, res.calibration
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Grand total", s["grand_total_text"] + ("" if s["total_is_complete"] else " ⚠"))
    m2.metric("Coins counted / detected", f"{s['counted_coins']} / {s['detected_coins']}")
    m3.metric("Scale", f"{cal.px_per_mm:.3f} px/mm" if cal.ok else "not calibrated")
    m4.metric("Needs review", s["ambiguous"] + s["unclassified"] + s["uncalibrated"])
    if not s["total_is_complete"]:
        st.caption("⚠ The total is INCOMPLETE or uncertain - see the warnings above and the "
                   "per-coin table.")

    left, right = st.columns(2)
    left.subheader("Original")
    left.image(to_rgb(img), width="stretch")
    right.subheader("Annotated")
    right.image(to_rgb(annotated), width="stretch")

    t1, t2, t3, t4 = st.tabs(["Totals", "Per-coin results", "Calibration", "Exports"])
    with t1:
        rows = [{"Denomination": r["label"], "Face value": r["value"], "Count": r["count"],
                 "of which ambiguous": r["ambiguous"], f"Subtotal ({cfg.currency.symbol})": r["subtotal"]}
                for r in s["per_denomination"]]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(f"**Grand total: {s['grand_total_text']}**  ·  unclassified: {s['unclassified']}"
                    f"  ·  ambiguous: {s['ambiguous']}  ·  without scale: {s['uncalibrated']}")
    with t2:
        df = pd.DataFrame(coin_rows(res.coins))
        if not df.empty:
            df["status"] = df["status"].map(lambda x: STATUS_TEXT.get(x, x))
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption("Confidence is a heuristic score (fit within tolerance × separation from the "
                       "next-closest denomination), NOT a calibrated probability.")
    with t3:
        st.write(f"**Mode:** {cal.mode}  \n**Reference:** {cal.reference_description or 'n/a'}  \n"
                 f"**Scale:** {f'{cal.px_per_mm:.4f} px/mm' if cal.ok else 'unavailable'}")
        if cal.details:
            st.json(cal.details)
        st.caption(f"{res.n_raw_circles} raw circle(s) detected; {res.n_excluded_circles} excluded "
                   "as part of the reference object.")
    with t4:
        ok, png = cv2.imencode(".png", annotated)
        stem = Path(upload.name).stem
        c1, c2, c3 = st.columns(3)
        if ok:
            c1.download_button("⬇ Annotated image (PNG)", png.tobytes(), f"{stem}_annotated.png", "image/png")
        c2.download_button("⬇ Full result (JSON)", json.dumps(res.to_dict(), indent=2), f"{stem}_result.json")
        buf = io.StringIO()
        pd.DataFrame(coin_rows(res.coins)).to_csv(buf, index=False)
        c3.download_button("⬇ Per-coin table (CSV)", buf.getvalue(), f"{stem}_coins.csv")


main()
