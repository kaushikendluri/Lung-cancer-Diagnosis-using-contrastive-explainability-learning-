"""PDF report generation using ReportLab."""
from __future__ import annotations

import datetime as dt
import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.ml.inference.pipeline import PredictionResult


def build_clinical_report(
    result: PredictionResult,
    triptych_png: bytes,
    montage_png: bytes | None = None,
    out_path: Path | None = None,
) -> bytes:
    """Build a 2-page PDF report and return its bytes. Optionally write to ``out_path``."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        title="LungAI — Diagnostic Report",
        author="LungAI",
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("title", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0c4a6e"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#0c4a6e"))
    body = styles["BodyText"]
    small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=9, textColor=colors.grey)

    story: list = []
    story.append(Paragraph("LungAI — Diagnostic Report", title_style))
    story.append(Paragraph(
        f"Generated {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        small,
    ))
    story.append(Spacer(1, 0.4 * cm))

    # Case summary table
    cls_color = {
        "normal": colors.HexColor("#16a34a"),
        "benign": colors.HexColor("#f59e0b"),
        "malignant": colors.HexColor("#dc2626"),
    }.get(result.predicted_class, colors.HexColor("#0ea5e9"))

    summary_rows = [
        ["Case ID", result.case_id],
        ["Predicted class", Paragraph(f"<b><font color='{cls_color.hexval()}'>{result.predicted_class.upper()}</font></b>", body)],
        ["Confidence", f"{result.confidence * 100:.2f}%"],
        ["Inference time", f"{result.inference_ms:.1f} ms"],
        ["Slices analyzed", str(result.num_slices)],
        ["Most-attended slice index", str(result.target_slice_index)],
    ]
    t = Table(summary_rows, colWidths=[5 * cm, 11 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e0f2fe")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.5 * cm))

    # Probabilities
    story.append(Paragraph("Class Probability Breakdown", h2))
    prob_rows = [["Class", "Probability"]]
    for name, p in result.probabilities.items():
        prob_rows.append([name.capitalize(), f"{p * 100:.2f}%"])
    pt = Table(prob_rows, colWidths=[5 * cm, 5 * cm])
    pt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0c4a6e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8")),
        ("ALIGN", (1, 1), (1, -1), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(pt)
    story.append(Spacer(1, 0.5 * cm))

    # Explainability metrics
    if result.metrics:
        story.append(Paragraph("Explainability Metrics", h2))
        ex_rows = [[k.upper(), f"{v:.4f}"] for k, v in result.metrics.items()]
        ext = Table([["Metric", "Value"]] + ex_rows, colWidths=[5 * cm, 5 * cm])
        ext.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0c4a6e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8")),
            ("ALIGN", (1, 1), (1, -1), "RIGHT"),
        ]))
        story.append(ext)
        story.append(Spacer(1, 0.4 * cm))

    # Triptych
    story.append(Paragraph("Grad-CAM Triptych (Original | Mask | Overlay)", h2))
    story.append(Image(io.BytesIO(triptych_png), width=16 * cm, height=5.5 * cm))
    story.append(Spacer(1, 0.4 * cm))

    # Page 2 — montage
    if montage_png:
        from reportlab.platypus import PageBreak

        story.append(PageBreak())
        story.append(Paragraph("Axial Slice Montage with Grad-CAM Overlay", h2))
        story.append(Image(io.BytesIO(montage_png), width=16 * cm, height=12 * cm))

    # Disclaimer
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(
        "<b>Disclaimer:</b> This report is generated by an AI research prototype "
        "(LungAI). It is <b>not a medical device</b> and must not be used as a "
        "substitute for diagnosis by a licensed physician.",
        small,
    ))

    doc.build(story)
    pdf_bytes = buf.getvalue()
    if out_path:
        Path(out_path).write_bytes(pdf_bytes)
    return pdf_bytes
