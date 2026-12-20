"""Individual Student Assessment - enter one student's data and get an explained risk estimate."""
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src import database, explainability, forms, prediction, report_generator as rg, ui
from src.codebook import fmt_value, label
from src.feature_engineering import FEATURE_SETS

ui.page_header("Individual Student Assessment", "Estimate one student's academic risk and see what drives it",
               "Explainable prediction")
dataset, _ = ui.require_data()
t = ui.get_thresholds()

# ------------------------------------------------------------------ setup
c1, c2 = st.columns([1.2, 1])
kind = c1.radio("Model", ["full", "early"], format_func=lambda k: FEATURE_SETS[k]["title"], key="assess_model",
                help="Use the early-warning model for new students who have no university results yet.")
bundle = ui.require_models(kind)
c1.caption(f"Algorithm: **{bundle['algorithm']}** · test Dropout recall "
           f"{bundle['test_metrics']['dropout_recall']:.2f}, F1 {bundle['test_metrics']['dropout_f1']:.2f}")

students = database.list_students()
start_options = ["Typical student (dataset medians)"] + [
    f"Saved student: {r.student_id}" + (f" – {r.reference}" if r.reference else "") for r in students.itertuples()]
start = c2.selectbox("Start from", start_options, key="assess_start",
                     help="Saved students are demonstration records created in Student Management.")
if start.startswith("Saved student"):
    sid = start.split(": ", 1)[1].split(" – ")[0]
    defaults = database.get_student(sid)
    linked_student = sid
    if kind == "full" and defaults.get("cu1_enrolled") is None:
        c2.warning("This student has no first-year results stored – fill them in below or use the early-warning model.")
else:
    defaults = forms.typical_student(dataset)
    linked_student = None

form_key = f"assess_{kind}_{start}"
with st.form("assessment_form"):
    values = forms.student_form_fields(dataset, defaults, include_curricular=(kind == "full"), key=form_key)
    submitted = st.form_submit_button("🎯 Predict", type="primary", width="stretch")

if submitted:
    try:
        clean = database.validate_student(values, require_curricular=(kind == "full"))
    except database.ValidationError as exc:
        st.error("Please fix the following before predicting:\n\n" + "\n".join(f"- {e}" for e in str(exc).splitlines()))
        st.stop()
    row = pd.DataFrame([{k: v for k, v in clean.items()}])
    if kind == "early":
        for f in database.CURRICULAR_FIELDS:
            row[f] = 0  # placeholders only for feature engineering; the early model does not use them
    with st.spinner("Predicting and computing explanation ..."):
        pred = prediction.predict_dropout(row, bundle, t).iloc[0]
        X = prediction.prepare_input(row, bundle)
        bg = bundle["train_reference"].sample(min(300, len(bundle["train_reference"])), random_state=0)
        factors, method = explainability.explain_single(bundle["pipeline"], X, bg, prediction.dropout_class_index(bundle))
    probs = {c: float(pred[f"p_{c.lower()}"]) for c in bundle["classes"]}
    risk = pred["risk_category"]
    tips = list(prediction.INTERVENTIONS[risk])
    if clean["tuition_fees_up_to_date"] == 0:
        tips.append("Tuition fees are not up to date – a referral to the financial-support office may help.")
    if clean["debtor"] == 1:
        tips.append("The student is recorded as a debtor – check whether a payment plan or grant is available.")
    if kind == "full" and (clean["cu1_enrolled"] or 0) + (clean["cu2_enrolled"] or 0) > 0:
        rate = ((clean["cu1_approved"] + clean["cu2_approved"]) /
                max(1, clean["cu1_enrolled"] + clean["cu2_enrolled"]))
        if rate < 0.5:
            tips.append(f"Only {rate:.0%} of first-year units were approved – review study load and offer tutoring.")
    st.session_state["last_assessment"] = {
        "student_id": linked_student, "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_kind": kind, "model_title": FEATURE_SETS[kind]["title"], "model_algorithm": bundle["algorithm"],
        "model_version": bundle["version"], "predicted_status": pred["predicted_status"], "probabilities": probs,
        "risk_category": risk, "thresholds": dict(t), "interventions": tips, "inputs": clean,
        "top_factors": [{"feature": r.feature, "value": r.value, "contribution": float(r.contribution)}
                        for r in factors.head(10).itertuples()],
        "explain_method": method, "saved": False,
    }

a = st.session_state.get("last_assessment")
if not a:
    ui.disclaimer()
    st.stop()
if a["model_kind"] != kind:
    st.info("The result below was produced with the other model. Press **Predict** to re-run with the selected one.")

# ------------------------------------------------------------------ results
ui.section("Assessment result", f"{a['model_algorithm']} · {a['model_title']} · {a['created_at']}")
p = a["probabilities"]
c1, c2, c3 = st.columns([1, 1, 1.2])
c1.markdown(f"<div class='ep-result'><div class='lbl'>Predicted academic status</div>"
            f"<div class='big'>{a['predicted_status']}</div><div>most likely of the three outcomes</div></div>",
            unsafe_allow_html=True)
c2.markdown(f"<div class='ep-result'><div class='lbl'>Dropout risk probability</div>"
            f"<div class='big'>{100 * p['Dropout']:.1f}%</div>{ui.risk_badge(a['risk_category'])}</div>",
            unsafe_allow_html=True)
with c3:
    st.markdown("<div class='lbl' style='font-size:.78rem;color:#5B6472;font-weight:600'>PROBABILITY OF EACH OUTCOME</div>",
                unsafe_allow_html=True)
    for cls in ("Graduate", "Enrolled", "Dropout"):
        st.progress(p[cls], text=f"{cls}: {100 * p[cls]:.1f}%")

c1, c2 = st.columns([1, 1.25])
with c1:
    th = a["thresholds"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * p["Dropout"], number={"suffix": "%", "font": {"size": 34}},
        title={"text": "Estimated dropout probability", "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": config.NAVY, "thickness": 0.25},
               "steps": [{"range": [0, 100 * th["low_max"]], "color": config.RISK_COLORS["Low"] + "40"},
                         {"range": [100 * th["low_max"], 100 * th["medium_max"]], "color": config.RISK_COLORS["Medium"] + "50"},
                         {"range": [100 * th["medium_max"], 100], "color": config.RISK_COLORS["High"] + "40"}]}))
    ui.show(fig, 300)
    st.caption(f"Bands: Low < {th['low_max']:.0%} ≤ Medium < {th['medium_max']:.0%} ≤ High (change them in the sidebar).")
with c2:
    f = pd.DataFrame(a["top_factors"]).iloc[::-1]
    f["name"] = [f"{label(x)} = {fmt_value(x, v)}" for x, v in zip(f["feature"], f["value"])]
    fig = go.Figure(go.Bar(x=100 * f["contribution"], y=f["name"], orientation="h",
                           marker_color=[config.RISK_COLORS["High"] if c > 0 else "#1757ac" for c in f["contribution"]],
                           hovertemplate="%{y}<br>%{x:+.1f} percentage points<extra></extra>"))
    fig.update_layout(title="Important factors influencing this prediction",
                      xaxis_title="Effect on dropout probability (percentage points)")
    ui.show(fig, 360)
    st.caption(f"Method: {a['explain_method']}. Red bars push the estimated dropout risk up, blue bars push it down, "
               "relative to an average student in the training data.")

ui.section("Suggested academic support actions", "Recommendations to discuss with the student – not guaranteed solutions")
for tip in a["interventions"]:
    st.markdown(f"- {tip}")
ui.disclaimer()

# ------------------------------------------------------------------ save / export
ui.section("Save & export")
c1, c2, c3 = st.columns(3)
with c1:
    if a["student_id"]:
        st.caption(f"Linked to saved student **{a['student_id']}**")
        save_new = False
    else:
        save_new = st.checkbox("Also create a new student record", value=False,
                               help="Stores the entered data as a demonstration record with a new unique ID.")
    reference = st.text_input("Optional reference (no personal data)", key="assess_ref", max_chars=60,
                              disabled=bool(a["student_id"]) or not save_new)
    if st.button("💾 Save assessment", disabled=a.get("saved", False), width="stretch"):
        try:
            sid = a["student_id"]
            if save_new and not sid:
                sid = database.add_student(a["inputs"], reference, require_curricular=(a["model_kind"] == "full"))
            aid = database.save_assessment(
                student_id=sid, model_kind=a["model_kind"], model_algorithm=a["model_algorithm"],
                model_version=a["model_version"], predicted_status=a["predicted_status"],
                probabilities=a["probabilities"], risk=a["risk_category"], thresholds=a["thresholds"],
                top_factors=a["top_factors"], interventions=a["interventions"], inputs=a["inputs"])
            a.update({"saved": True, "student_id": sid, "assessment_id": aid})
            st.success(f"Saved assessment #{aid}" + (f" for {sid}" if sid else ""))
        except database.ValidationError as exc:
            st.error(f"Could not save: {exc}")
        except Exception as exc:
            st.error(f"Database error: {exc}")
with c2:
    pdf = rg.assessment_pdf(a)
    st.download_button("📄 Download PDF report", pdf,
                       file_name=f"assessment_{a.get('student_id') or 'adhoc'}_{a['created_at'][:10]}.pdf",
                       mime="application/pdf", type="primary", width="stretch")
with c3:
    flat = {"student_id": a.get("student_id"), "created_at": a["created_at"], "model": a["model_algorithm"],
            "model_version": a["model_version"], "predicted_status": a["predicted_status"],
            **{f"p_{k.lower()}": v for k, v in a["probabilities"].items()}, "risk_category": a["risk_category"],
            **a["inputs"]}
    st.download_button("⬇️ Download as CSV", rg.to_csv_bytes(pd.DataFrame([flat])), "assessment.csv", "text/csv",
                       width="stretch")
