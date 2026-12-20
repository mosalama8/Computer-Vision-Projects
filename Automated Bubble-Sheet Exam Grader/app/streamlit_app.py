"""Streamlit UI:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import pandas as pd
import streamlit as st

from bubblegrader.analysis import item_analysis
from bubblegrader.annotate import annotate
from bubblegrader.config import Config, load_config
from bubblegrader.imageio import load_image
from bubblegrader.key import AnswerKey, parse_key_csv, parse_key_string
from bubblegrader.models import GraderError
from bubblegrader.overrides import Overrides, apply_manual_overrides, overrides_to_csv, parse_overrides
from bubblegrader.pipeline import flag_duplicate_ids, grade_image
from bubblegrader.reports import (answers_matrix_csv, item_analysis_csv, results_csv, review_queue_csv,
                                  review_rows, summary_dict)
from bubblegrader.template import render_template

import json

st.set_page_config(page_title="Bubble-sheet grader", layout="wide")
st.title("Bubble-sheet exam grader")
st.caption("Photographed answer sheets -> scores, review queue and item analysis. "
           "Sheets marked NEEDS REVIEW may be mis-scored until a person checks them.")

DEFAULT_CFG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


@st.cache_resource
def get_cfg() -> Config:
    return load_config(DEFAULT_CFG)


cfg = get_cfg()
with st.sidebar:
    st.header("Settings")
    mark = st.slider("Mark threshold (fill)", 0.2, 0.9, cfg.grading.mark_threshold, 0.01,
                     help="A bubble counts as marked at or above this fill ratio.")
    faint = st.slider("Faint threshold", 0.05, 0.4, cfg.grading.faint_threshold, 0.01,
                      help="Between this and the mark threshold the answer is 'ambiguous' and goes to review.")
    policy = st.selectbox("Ambiguous answers", ["tentative", "zero"],
                          help="tentative: score the strongest option; zero: score 0 until reviewed.")
    penalty = st.number_input("Wrong-answer penalty (points)", 0.0, 5.0, 0.0, 0.25)
    d = cfg.to_dict()
    d["grading"].update(mark_threshold=mark, faint_threshold=faint, ambiguous_policy=policy, wrong_penalty=penalty)
    try:
        cfg = Config.from_dict(d)
    except GraderError as exc:
        st.error(str(exc))
        st.stop()

tab_run, tab_review, tab_items, tab_template = st.tabs(["1 Grade", "2 Review", "3 Item analysis", "Print template"])

with tab_template:
    st.write("Print at 100% / actual size on A4, white paper. Do not use 'fit to page'.")
    img = render_template(cfg, 100)
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=420)
    full = render_template(cfg, 200)
    st.download_button("Download PNG (200 dpi)", cv2.imencode(".png", full)[1].tobytes(), "answer_sheet.png")
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB)).save(buf, "PDF", resolution=200.0)
    st.download_button("Download PDF", buf.getvalue(), "answer_sheet.pdf")

with tab_run:
    c1, c2 = st.columns(2)
    with c1:
        key_file = st.file_uploader("Answer key CSV (question,answer[,points])", type=["csv"])
        key_text = st.text_input("...or key string (one letter per question, '-' to skip)")
    with c2:
        files = st.file_uploader("Sheet photos", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
                                 accept_multiple_files=True)
    key: AnswerKey | None = None
    try:
        if key_file is not None:
            key = parse_key_csv(key_file.getvalue().decode("utf-8-sig"), cfg)
        elif key_text.strip():
            key = parse_key_string(key_text, cfg)
    except GraderError as exc:
        st.error(f"Answer key problem: {exc}")

    if st.button("Grade sheets", type="primary", disabled=not (key and files)):
        results, dbg, bar = [], {}, st.progress(0.0)
        for i, f in enumerate(files):
            try:
                res, dd = grade_image(load_image(f.getvalue()), f.name, cfg, key)
            except GraderError as exc:
                from bubblegrader.pipeline import failed_result
                res, dd = failed_result(f.name, str(exc), "load_error"), None
            results.append(res)
            if dd is not None:
                dbg[f.name] = dd
            bar.progress((i + 1) / len(files))
        flag_duplicate_ids(results)
        st.session_state.update(raw=results, dbg=dbg, key=key, cfg=cfg, overrides={})

def _current():
    if "raw" not in st.session_state:
        return None
    ov: Overrides = st.session_state["overrides"]
    return apply_manual_overrides(st.session_state["raw"], st.session_state["key"], st.session_state["cfg"], ov)

results = _current()
with tab_run:
    if results:
        key_, cfg_ = st.session_state["key"], st.session_state["cfg"]
        n_rev = sum(r.status == "needs_review" for r in results)
        n_fail = sum(r.status == "failed" for r in results)
        a, b, c = st.columns(3)
        a.metric("Graded", sum(r.status == "graded" for r in results))
        b.metric("Need review", n_rev)
        c.metric("Failed", n_fail)
        df = pd.read_csv(io.StringIO(results_csv(results)), dtype=str).fillna("")
        st.dataframe(df, width="stretch", hide_index=True)
        ia = item_analysis(results, key_, cfg_)
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("results.csv", results_csv(results))
            zf.writestr("answers_matrix.csv", answers_matrix_csv(results, cfg_))
            zf.writestr("item_analysis.csv", item_analysis_csv(ia, cfg_))
            zf.writestr("review_queue.csv", review_queue_csv(results))
            zf.writestr("summary.json", json.dumps(summary_dict(results, ia, key_, cfg_), indent=2))
            zf.writestr("overrides.csv", overrides_to_csv(st.session_state["overrides"]))
        st.download_button("Download all reports (zip)", z.getvalue(), "grading_output.zip")

with tab_review:
    if not results:
        st.info("Grade some sheets first.")
    else:
        key_, cfg_, dbg = st.session_state["key"], st.session_state["cfg"], st.session_state["dbg"]
        queue = [r for r in results if r.status != "graded"]
        if not queue:
            st.success("Nothing needs review.")
        else:
            by_name = {r.file: r for r in queue}
            name = st.selectbox("Sheet to review", list(by_name), format_func=lambda n: f"{n}  ({by_name[n].status})")
            r = by_name[name]
            left, right = st.columns([3, 2])
            with left:
                if name in dbg:
                    st.image(cv2.cvtColor(annotate(r, dbg[name], cfg_, key_, 1100), cv2.COLOR_BGR2RGB),
                             caption="green = correct, red = wrong, blue = keyed answer, orange = needs a look")
            with right:
                for f in r.flags:
                    (st.error if f.severity in ("review", "error") else st.warning)(f.message)
                ov = st.session_state["overrides"].setdefault(name, {})
                qs = sorted({f.question for f in r.review_flags if f.question})
                labels = ["(keep)"] + list(cfg_.option_labels) + ["blank"]
                for q in qs:
                    cur = ov.get(str(q))
                    idx = 0 if cur is None else (len(labels) - 1 if cur == "-" else labels.index(cur))
                    pick = st.selectbox(f"Q{q} - correct reading", labels, index=idx, key=f"{name}-{q}")
                    if pick == "(keep)":
                        ov.pop(str(q), None)
                    else:
                        ov[str(q)] = "-" if pick == "blank" else pick
                if cfg_.layout.id_digits and any(f.code.startswith("id_") or f.code == "duplicate_id" for f in r.flags):
                    sid = st.text_input("Student ID (corrected)", value=ov.get("ID", ""), key=f"{name}-id")
                    if sid.strip():
                        ov["ID"] = sid.strip()
                    else:
                        ov.pop("ID", None)
                if not ov:
                    st.session_state["overrides"].pop(name, None)
                st.caption("Corrections apply immediately to scores and the exports.")
        up = st.file_uploader("Load saved overrides.csv", type=["csv"], key="ov_up")
        if up is not None and st.button("Apply uploaded overrides"):
            try:
                st.session_state["overrides"] = parse_overrides(up.getvalue().decode("utf-8-sig"), cfg_)
                st.rerun()
            except GraderError as exc:
                st.error(str(exc))

with tab_items:
    if not results:
        st.info("Grade some sheets first.")
    else:
        key_, cfg_ = st.session_state["key"], st.session_state["cfg"]
        ia = item_analysis(results, key_, cfg_)
        e = ia.exam
        st.write(f"**{e.n_sheets} sheets** - mean {e.mean}, median {e.median}, sd {e.sd}, "
                 f"range {e.min}-{e.max}, KR-20 {e.kr20 if e.kr20 is not None else 'n/a'}")
        st.caption(e.note + " Statistics include tentative scores of sheets still awaiting review. "
                   "Discrimination needs >= 10 sheets.")
        rows = pd.DataFrame(ia.rows(cfg_.option_labels))
        if len(rows):
            st.bar_chart(rows.set_index("question")["facility"], y_label="facility (share correct)")
            st.dataframe(rows, width="stretch", hide_index=True)
