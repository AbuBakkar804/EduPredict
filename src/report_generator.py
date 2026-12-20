"""
report_generator.py - PDF, CSV and Excel exports.

PDFs are built with ReportLab "platypus" (flowable layout: paragraphs, tables,
drawings flow down the page and break across pages automatically).

  assessment_pdf()        one student's risk assessment
  model_comparison_pdf()  comparison of every trained dropout model
  dataset_summary_pdf()   overview of a dataset (size, target split, statistics)
  to_excel_bytes()        several DataFrames -> one .xlsx file with one sheet each
"""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

import config
from src.codebook import fmt_value, label

NAVY = colors.HexColor(config.NAVY)
BLUE = colors.HexColor(config.BLUE)
LIGHT = colors.HexColor("#EEF3FB")
MUTED = colors.HexColor(config.TEXT_MUTED)
RISK = {k: colors.HexColor(v) for k, v in config.RISK_COLORS.items()}

_styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=_styles["Heading1"], fontName="Helvetica-Bold", fontSize=17,
                    textColor=NAVY, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=_styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                    textColor=NAVY, spaceBefore=10, spaceAfter=5)
BODY = ParagraphStyle("Body", parent=_styles["BodyText"], fontName="Helvetica", fontSize=10.5,
                      leading=14, alignment=TA_LEFT)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=8.5, leading=11, textColor=MUTED)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=9, leading=11.5)


_UNSAFE = {"≤": "<=", "≥": ">=", "→": "->", "−": "-", "★": "*", "■": ""}


def safe(text) -> str:
    """Built-in PDF fonts only cover Western characters; replace the few others we use."""
    text = str(text)
    for k, v in _UNSAFE.items():
        text = text.replace(k, v)
    return text


def _header_footer(title: str):
    def draw(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 1.6 * cm, w, 1.6 * cm, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 12)
        canvas.drawString(1.8 * cm, h - 1.0 * cm, config.APP_FULL_NAME)
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(w - 1.8 * cm, h - 1.0 * cm, title)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(1.8 * cm, 1.0 * cm, f"{config.PROJECT_TITLE}  ·  generated {datetime.now():%Y-%m-%d %H:%M}")
        canvas.drawRightString(w - 1.8 * cm, 1.0 * cm, f"Page {doc.page}")
        canvas.restoreState()
    return draw


def _doc(buffer, title):
    return SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                             topMargin=2.4 * cm, bottomMargin=1.8 * cm, title=title, author=config.APP_NAME)


def _table(rows, col_widths=None, header=True, zebra=True):
    def cell(value, is_header):
        if hasattr(value, "wrap"):          # already a flowable
            return value
        text = safe(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return Paragraph(f"<font color='white'><b>{text}</b></font>" if is_header else text, CELL)

    data = [[cell(c, header and i == 0) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D5DCE6")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for i in range(1 if header else 0, len(data)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(style))
    return t


def _prob_chart(probabilities: dict) -> Drawing:
    names = list(probabilities.keys())
    values = [round(100 * probabilities[n], 1) for n in names]
    d = Drawing(16 * cm, 3.6 * cm)
    chart = HorizontalBarChart()
    chart.x, chart.y, chart.width, chart.height = 2.6 * cm, 0.3 * cm, 12 * cm, 3.0 * cm
    chart.data = [values]
    chart.valueAxis.valueMin, chart.valueAxis.valueMax, chart.valueAxis.valueStep = 0, 100, 20
    chart.categoryAxis.categoryNames = names
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.bars.strokeColor = None
    for i, n in enumerate(names):
        chart.bars[(0, i)].fillColor = colors.HexColor(config.STATUS_COLORS.get(n, config.BLUE))
    chart.barLabelFormat = "%.1f%%"
    chart.barLabels.fontName = "Helvetica"
    chart.barLabels.fontSize = 8
    chart.barLabels.nudge = 14
    d.add(chart)
    return d


# ----------------------------------------------------------------------------
# 1. Individual assessment
# ----------------------------------------------------------------------------
def assessment_pdf(a: dict) -> bytes:
    """
    a: dict with keys student_id, created_at, model_algorithm, model_version, model_kind,
       predicted_status, probabilities{Dropout, Enrolled, Graduate}, risk_category,
       thresholds, top_factors[list of dict feature/value/contribution], interventions[list], inputs{}.
    """
    buf = io.BytesIO()
    doc = _doc(buf, "Student risk assessment")
    risk = a["risk_category"]
    story = [Paragraph("Student Academic Risk Assessment", H1),
             Paragraph(f"Student ID: <b>{a.get('student_id') or 'Not saved (ad-hoc assessment)'}</b> &nbsp;·&nbsp; "
                       f"Prediction date: <b>{a.get('created_at', datetime.now().isoformat(timespec='seconds'))}</b>",
                       BODY), Spacer(1, 8)]

    p = a["probabilities"]
    summary = Table([[
        Paragraph(f"<b>Predicted status</b><br/><font size=14>{a['predicted_status']}</font>", BODY),
        Paragraph(f"<b>Estimated dropout probability</b><br/><font size=14>{100 * p['Dropout']:.1f}%</font>", BODY),
        Paragraph(f"<b>Risk category</b><br/><font size=14 color='{config.RISK_COLORS[risk]}'><b>"
                  f"{risk.upper()} RISK</b></font>", BODY),
    ]], colWidths=[5.6 * cm] * 3)
    summary.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, BLUE), ("INNERGRID", (0, 0), (-1, -1), 0.3, BLUE),
                                 ("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("TOPPADDING", (0, 0), (-1, -1), 8),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [summary, Spacer(1, 6), Paragraph("Class probabilities (%)", H2), _prob_chart(p)]

    t = a.get("thresholds") or config.DEFAULT_RISK_THRESHOLDS
    story.append(Paragraph(
        f"Risk thresholds used: Low below {t['low_max']:.0%}, Medium from {t['low_max']:.0%} to below "
        f"{t['medium_max']:.0%}, High from {t['medium_max']:.0%} "
        f"(on the estimated probability of Dropout).", SMALL))

    story += [Paragraph("Model information", H2), _table([
        ["Item", "Value"],
        ["Model", f"{a['model_algorithm']} – {a.get('model_title', a['model_kind'])}"],
        ["Model version", a["model_version"]],
        ["Training data", "UCI Predict Students' Dropout and Academic Success (4,424 records)"],
    ], col_widths=[4.5 * cm, 12.4 * cm])]

    if a.get("top_factors"):
        rows = [["Feature", "Value entered", "Effect on dropout probability"]]
        for f in a["top_factors"][:10]:
            c = f["contribution"]
            rows.append([label(f["feature"]), fmt_value(f["feature"], f["value"]), f"{'+' if c >= 0 else '-'}{abs(100 * c):.1f} pts "
                                               f"({'raises' if c >= 0 else 'lowers'} risk)"])
        story += [Paragraph("Most influential factors for this prediction", H2),
                  _table(rows, col_widths=[7 * cm, 4.4 * cm, 5.5 * cm]),
                  Paragraph(safe(a.get("explain_method", "")), SMALL)]

    story += [Paragraph("Suggested support actions (recommendations, not guaranteed solutions)", H2)]
    for item in a.get("interventions", []):
        story.append(Paragraph(f"• {item}", BODY))

    key_inputs = ["course", "age_at_enrollment", "gender", "admission_grade", "previous_qualification",
                  "previous_qualification_grade", "scholarship_holder", "tuition_fees_up_to_date", "debtor",
                  "application_mode", "cu1_enrolled", "cu1_approved", "cu1_grade", "cu2_enrolled",
                  "cu2_approved", "cu2_grade"]
    inputs = a.get("inputs", {})
    rows = [["Assessment detail", "Value"]] + [[label(k), "not yet available" if inputs[k] is None else fmt_value(k, inputs[k])]
                                              for k in key_inputs if k in inputs]
    story += [KeepTogether([Paragraph("Student assessment details", H2), _table(rows, col_widths=[9 * cm, 7.9 * cm])])]

    story += [Spacer(1, 10), Paragraph(
        "<b>Important:</b> this report contains a statistical estimate produced by a machine-learning model trained "
        "on historical records from one Portuguese higher-education institution. It is not a certainty and must not "
        "be used as the sole basis for any decision about a student.", SMALL)]
    doc.build(story, onFirstPage=_header_footer("Risk assessment"), onLaterPages=_header_footer("Risk assessment"))
    return buf.getvalue()


# ----------------------------------------------------------------------------
# 2. Model comparison
# ----------------------------------------------------------------------------
def model_comparison_pdf(metrics: dict, registry: dict | None = None) -> bytes:
    buf = io.BytesIO()
    doc = _doc(buf, "Model comparison report")
    story = [Paragraph("Dropout Prediction – Model Comparison Report", H1)]
    if registry:
        story.append(Paragraph(
            f"Training date: {registry.get('training_date', '–')} · Dataset rows: "
            f"{registry.get('dropout', {}).get('dataset_rows', '–')} · Train/test: "
            f"{metrics['split']['train']}/{metrics['split']['test']} (stratified) · "
            f"{metrics['split']['cv_folds']}-fold cross-validation", BODY))
    story.append(Paragraph(
        "<b>Selection criterion:</b> the model with the highest cross-validated F1-score for the Dropout class "
        "on the training split is selected (tie-break: CV macro F1). The test split is used only to report "
        "final performance. Accuracy alone is not used because missing at-risk students is the costliest error.",
        BODY))
    for fs_key, fs in metrics["feature_sets"].items():
        story += [Paragraph(fs["title"], H2)]
        rows = [["Model", "CV Drop. F1", "Drop. F1", "Drop. Recall", "Drop. Prec.", "Acc.", "Macro F1", "AUC"]]
        for name, r in fs["results"].items():
            sel = " (selected)" if name == fs["selected_model"] else ""
            rows.append([name + sel, f"{r['cv_dropout_f1']:.3f}", f"{r['dropout_f1']:.3f}", f"{r['dropout_recall']:.3f}",
                         f"{r['dropout_precision']:.3f}", f"{r['accuracy']:.3f}", f"{r['f1_macro']:.3f}",
                         f"{r.get('roc_auc_ovr_macro', 0):.3f}"])
        story += [_table(rows, col_widths=[4.3 * cm] + [1.8 * cm] * 7),
                  Paragraph(f"Selected model: {fs['selected_model']}. Test-set metrics unless marked CV. "
                            "Drop. = Dropout class; Prec. = precision; Acc. = accuracy; AUC = one-vs-rest macro ROC-AUC.",
                            SMALL)]
        best = fs["results"][fs["selected_model"]]
        cm_ = best["confusion_matrix"]
        names = best["class_names"]
        rows = [["Actual \\ Predicted"] + names] + [[names[i]] + [str(v) for v in cm_[i]] for i in range(len(names))]
        story += [Spacer(1, 4), Paragraph(f"Confusion matrix – {fs['selected_model']} (test set)", BODY),
                  _table(rows, col_widths=[4.2 * cm] + [3 * cm] * len(names))]
        params = best.get("best_params", {})
        if params:
            story.append(Paragraph("Tuned hyper-parameters: " + ", ".join(
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in params.items()), SMALL))
    story += [Spacer(1, 8), Paragraph(
        "All values were computed by src/train_models.py on the UCI dataset; they are not typed in manually.", SMALL)]
    doc.build(story, onFirstPage=_header_footer("Model comparison"), onLaterPages=_header_footer("Model comparison"))
    return buf.getvalue()


# ----------------------------------------------------------------------------
# 3. Dataset summary
# ----------------------------------------------------------------------------
def dataset_summary_pdf(df: pd.DataFrame, title: str, target: str | None, source: str,
                        columns_to_describe: list[str] | None = None) -> bytes:
    buf = io.BytesIO()
    doc = _doc(buf, "Dataset summary")
    story = [Paragraph(f"Dataset Summary – {title}", H1), Paragraph(f"Source: {source}", BODY), Spacer(1, 6)]
    story += [_table([["Property", "Value"], ["Rows", f"{len(df):,}"], ["Columns", str(df.shape[1])],
                      ["Missing values", f"{int(df.isna().sum().sum()):,}"],
                      ["Duplicate rows", f"{int(df.duplicated().sum()):,}"]], col_widths=[6 * cm, 10.9 * cm])]
    if target and target in df.columns:
        vc = df[target].value_counts()
        rows = [["Class", "Students", "Share"]] + [[str(k), f"{v:,}", f"{100 * v / len(df):.1f}%"] for k, v in vc.items()]
        story += [Paragraph(f"Target distribution ({label(target)})", H2), _table(rows, col_widths=[6 * cm, 5 * cm, 5.9 * cm])]
    cols = columns_to_describe or df.select_dtypes("number").columns[:15].tolist()
    desc = df[cols].describe().T
    rows = [["Feature", "Mean", "Std", "Min", "Median", "Max"]] + [
        [label(c), f"{r['mean']:.2f}", f"{r['std']:.2f}", f"{r['min']:.2f}", f"{r['50%']:.2f}", f"{r['max']:.2f}"]
        for c, r in desc.iterrows()]
    story += [Paragraph("Statistical summary of key numeric features", H2),
              _table(rows, col_widths=[6.4 * cm] + [2.1 * cm] * 5)]
    doc.build(story, onFirstPage=_header_footer("Dataset summary"), onLaterPages=_header_footer("Dataset summary"))
    return buf.getvalue()


# ----------------------------------------------------------------------------
# 4. CSV / Excel
# ----------------------------------------------------------------------------
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes | None:
    """Return .xlsx bytes, or None when openpyxl is not installed."""
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        return None
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            for col_cells in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells[:200])
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(10, width + 2), 50)
    return buf.getvalue()


def model_comparison_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for fs_key, fs in metrics["feature_sets"].items():
        for name, r in fs["results"].items():
            rows.append({"feature_set": fs["title"], "model": name, "selected": name == fs["selected_model"],
                         "cv_dropout_f1": r["cv_dropout_f1"], "test_dropout_f1": r["dropout_f1"],
                         "test_dropout_recall": r["dropout_recall"], "test_dropout_precision": r["dropout_precision"],
                         "test_accuracy": r["accuracy"], "test_balanced_accuracy": r["balanced_accuracy"],
                         "test_f1_macro": r["f1_macro"], "test_roc_auc_ovr": r.get("roc_auc_ovr_macro")})
    return pd.DataFrame(rows)
