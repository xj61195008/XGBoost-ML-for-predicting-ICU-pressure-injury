"""PIsApp research demonstration for ICU pressure injury assessment."""

from pathlib import Path

import numpy as np
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
THRESHOLD = 0.50
# Ordered for display. The model's own feature names determine the matrix order.
EXAMPLE = {
    "Days_in_ICU": 7,
    "Serum_Albumin": 35.0,
    "Neutrophil_Count": 7.5,
    "Glucose": 8.0,
    "Department_Transfer": False,
    "Consciousness": True,
    "Mechanical_Ventilation": True,
    "Sedatives": False,
    "Warming_Blanket": True,
    "Smoking_History": True,
}
LABELS = {
    "Days_in_ICU": "Days in ICU",
    "Serum_Albumin": "Serum albumin",
    "Glucose": "Glucose",
    "Neutrophil_Count": "Neutrophil count",
    "Consciousness": "Coma",
    "Department_Transfer": "Interdepartmental transfer",
    "Mechanical_Ventilation": "Mechanical ventilation",
    "Sedatives": "Sedative use",
    "Warming_Blanket": "Warming blanket",
    "Smoking_History": "Smoking history",
}
st.set_page_config(page_title="PIsApp", layout="wide", initial_sidebar_state="collapsed")
st.html(ROOT / "style.css")


@st.cache_resource
def load_model():
    booster = xgb.Booster(params={"nthread": 1})
    booster.load_model(ROOT / "model.json")
    if set(booster.feature_names) != set(EXAMPLE):
        raise ValueError("Input names do not match the fitted model.")
    return booster


def predict(values):
    model = load_model()
    names = model.feature_names
    array = np.asarray([[values[name] for name in names]], dtype=np.float32)
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("Supply finite, nonnegative values for every input.")
    data = xgb.DMatrix(array, feature_names=names, nthread=1)
    probability = float(model.predict(data)[0])
    effects = model.predict(data, pred_contribs=True)[0].astype(float)
    margin = float(model.predict(data, output_margin=True)[0])
    if not np.isclose(effects.sum(), margin, atol=1e-5):
        raise ArithmeticError("SHAP values could not be reconciled with model output.")
    return probability, dict(zip(names, effects[:-1])), effects[-1], margin


def signed(x):
    return f"{x:+.3f}".replace("-", "−")


def explanation(values):
    p, effects, baseline, margin = predict(values)
    positive = p > THRESHOLD
    level = "Above threshold" if positive else "Below threshold"
    if p == THRESHOLD:
        level = "At threshold"
    scale = max(abs(x) for x in effects.values()) or 1.0
    rows = []
    for name, effect in sorted(effects.items(), key=lambda x: -abs(x[1])):
        direction = "plus" if effect >= 0 else "minus"
        width = 49 * abs(effect) / scale
        rows.append(f"""
            <div class="row">
              <div class="feature">{LABELS[name]}</div>
              <div class="track" aria-hidden="true"><span class="bar {direction}"
                  style="width:{width:.3f}%"></span></div>
              <div class="value {direction}ink">{signed(effect)}</div>
            </div>""")
    return f"""
        <div class="ui">
          <div class="summary">
            <div><div class="note">Estimated probability</div>
              <div class="prob">{p * 100:.2f}<span>%</span></div></div>
            <div class="status"><div class="tag {'high' if positive else ''}">{level}</div>
              <div class="note">Classification threshold {THRESHOLD:.2f}</div></div>
          </div>
          <div class="chhead"><span class="subhead">Feature contributions</span>
            <span class="note">SHAP values in log-odds</span></div>
          <div class="row caption"><span>Input</span>
            <span class="direction"><span class="minusink">← Lower</span>
              <span class="plusink">Higher →</span></span>
            <span style="text-align:right">Value</span></div>
          {''.join(rows)}
          <div class="note baseline"><span>Baseline {signed(baseline)}</span>
            <span>Model output {signed(margin)} log-odds</span></div>
        </div>"""


def reset():
    st.session_state.update(EXAMPLE)


if "Days_in_ICU" not in st.session_state:
    reset()

st.html("""
    <div class="ui brand"><strong>PIsApp</strong>
      <span class="topic">ICU pressure injury risk</span>
      <span class="badge">Research prototype</span></div>""")

left, right = st.columns([0.97, 1.13], gap="medium")
with left, st.container(key="entry"):
    label = "Synthetic example" if all(st.session_state[k] == v for k, v in EXAMPLE.items()) else "Custom simulation"
    st.html(f"""<div class="ui entrytop"><span class="subhead">Case inputs</span>
               <span class="note">{label}</span></div>""")
    with st.form("inputs", border=False):
        a, b = st.columns(2)
        a.number_input("Days in ICU", min_value=0, step=1, key="Days_in_ICU")
        b.number_input("Serum albumin (g/L)", min_value=0.0, step=0.1,
                       format="%.1f", key="Serum_Albumin")
        a.number_input("Neutrophils (×10⁹/L)", min_value=0.0, step=0.1,
                       format="%.1f", key="Neutrophil_Count")
        b.number_input("Glucose (mmol/L)", min_value=0.0, step=0.1,
                       format="%.1f", key="Glucose")
        st.html('<div class="ui inputgroup">Select all that apply</div>')
        a, b = st.columns(2)
        a.checkbox(LABELS["Consciousness"], key="Consciousness")
        a.checkbox(LABELS["Mechanical_Ventilation"], key="Mechanical_Ventilation")
        a.checkbox(LABELS["Department_Transfer"], key="Department_Transfer")
        b.checkbox(LABELS["Sedatives"], key="Sedatives")
        b.checkbox(LABELS["Warming_Blanket"], key="Warming_Blanket")
        b.checkbox(LABELS["Smoking_History"], key="Smoking_History")
        a, b = st.columns(2)
        a.form_submit_button("Predict", type="primary", width="stretch")
        b.form_submit_button("Reset example", on_click=reset, width="stretch")
    st.html("""<div class="ui note example">Estimates refer to the ICU stay.
                 Repeated risk assessments have not been validated.</div>""")

with right, st.container(key="score"):
    case = {name: st.session_state[name] for name in EXAMPLE}
    try:
        st.html(explanation(case))
    except ValueError:
        st.error("Please check that all four numeric inputs are finite and nonnegative.")
    if case["Days_in_ICU"] == 0 or case["Days_in_ICU"] > 108:
        st.caption("The study included stays of 1–108 days. This duration falls outside that range.")

st.caption("Research demonstration only. Use synthetic data. Do not use these estimates to guide patient care.")
