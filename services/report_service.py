"""Génération du rapport PDF (reportlab) avec graphiques matplotlib."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

from services import analytics_service as an  # noqa: E402
from utils.helpers import DAY_SHORT_FR, MONTH_SHORT_FR  # noqa: E402
from utils.validators import TARGET_COL  # noqa: E402

BLUE, GREEN, INK, GREY = "#2563EB", "#16A34A", "#0B1220", "#64748B"
NOTICE = ("Données synthétiques générées par simulation : ces résultats ne proviennent pas de compteurs "
          "électriques réels.")


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def make_chart_images(df: pd.DataFrame) -> list[tuple[str, bytes]]:
    """Graphiques de l'historique : tendance, profil horaire, jours de la semaine, mois."""
    charts = []
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    if "timestamp" in df.columns:
        daily = an.resample_series(df, "D")
        fig, ax = plt.subplots(figsize=(7.2, 2.8))
        ax.plot(daily["timestamp"], daily["mean_kwh"], color=BLUE, lw=0.8, alpha=0.6, label="Moyenne journalière")
        ax.plot(daily["timestamp"], daily["mean_kwh"].rolling(7, min_periods=1).mean(), color=GREEN, lw=1.8,
                label="Moyenne mobile 7 jours")
        ax.set_ylabel("kWh"); ax.set_title("Évolution de la consommation"); ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        charts.append(("Évolution de la consommation", _png(fig)))
    by_hour = an.mean_by(df, "_hour")
    if by_hour["key"].notna().any():
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        ax.bar(by_hour["key"].astype(int), by_hour["mean_kwh"], color=BLUE)
        ax.set_xlabel("Heure"); ax.set_ylabel("kWh moyen"); ax.set_title("Consommation moyenne par heure")
        ax.set_xticks(range(0, 24, 2)); ax.grid(axis="y", alpha=0.25)
        charts.append(("Profil horaire", _png(fig)))
    by_dow = an.mean_by(df, "_dow")
    if by_dow["key"].notna().any():
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        ax.bar([DAY_SHORT_FR[int(i)] for i in by_dow["key"]], by_dow["mean_kwh"],
               color=[BLUE if i < 5 else GREEN for i in by_dow["key"]])
        ax.set_ylabel("kWh moyen"); ax.set_title("Consommation moyenne par jour de la semaine")
        ax.grid(axis="y", alpha=0.25)
        charts.append(("Jours de la semaine", _png(fig)))
    by_month = an.mean_by(df, "_month")
    if by_month["key"].notna().any():
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        ax.bar([MONTH_SHORT_FR[int(i) - 1] for i in by_month["key"]], by_month["mean_kwh"], color=BLUE)
        ax.set_ylabel("kWh moyen"); ax.set_title("Consommation moyenne par mois"); ax.grid(axis="y", alpha=0.25)
        charts.append(("Saisonnalité", _png(fig)))
    return charts


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontName="Helvetica-Bold", fontSize=22, textColor=colors.HexColor(INK),
                                alignment=0, spaceAfter=4),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=10, textColor=colors.HexColor(GREY), spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14,
                             textColor=colors.HexColor(BLUE), spaceBefore=14, spaceAfter=6),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=9.5, leading=13),
        "small": ParagraphStyle("sm", parent=base["Normal"], fontSize=8, leading=10, textColor=colors.HexColor(GREY)),
    }


def _table(rows: list[list], col_widths=None, header=True) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")])]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BLUE)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def build_report(df: pd.DataFrame, source_label: str, *, include_summary=True, include_stats=True,
                 include_charts=True, predictions: pd.DataFrame | None = None, prediction_metrics: dict | None = None,
                 history: pd.DataFrame | None = None, anomalies: pd.DataFrame | None = None,
                 anomaly_method: str = "", recommendations: list[dict] | None = None,
                 model_label: str = "") -> bytes:
    """Assemble le PDF et renvoie ses octets."""
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="Rapport SmartEnergy AI", author="SmartEnergy AI")
    story = [Paragraph("SmartEnergy AI — Rapport d'analyse", st["title"]),
             Paragraph(f"Généré le {datetime.now():%d/%m/%Y à %H:%M} · Source : {escape(source_label)}"
                       + (f" · Modèle : {escape(model_label)}" if model_label else ""), st["sub"]),
             Paragraph(escape(NOTICE), st["small"])]

    if include_summary:
        k = an.kpis(df)
        story.append(Paragraph("1. Résumé des consommations", st["h1"]))
        period = f"{k['start']:%d/%m/%Y} au {k['end']:%d/%m/%Y}" if k["start"] is not None else "n/a"
        rows = [["Indicateur", "Valeur"],
                ["Période analysée", period], ["Nombre de mesures", f"{k['n']:,}".replace(",", " ")],
                ["Consommation totale", f"{k['total_kwh']:,.0f} kWh".replace(",", " ")],
                ["Consommation moyenne", f"{k['mean_kwh']:.1f} kWh"],
                ["Consommation maximale", f"{k['max_kwh']:.1f} kWh" + (f" ({k['max_at']:%d/%m/%Y %Hh})" if k["max_at"] is not None else "")],
                ["Consommation minimale", f"{k['min_kwh']:.1f} kWh"]]
        story.append(_table(rows, [6 * cm, 10 * cm]))
        trend = an.trend_summary(df)
        if trend:
            story += [Spacer(1, 6), Paragraph(
                f"Tendance linéaire de la consommation journalière : {trend['slope_per_30d']:+.2f} kWh par 30 jours "
                f"(R² = {trend['r2']:.3f}). Un R² faible indique que la tendance linéaire explique peu de variation "
                "(la saisonnalité domine).", st["body"])]

    if include_stats:
        story.append(Paragraph("2. Statistiques descriptives", st["h1"]))
        d = an.describe(df).reset_index().rename(columns={"index": "variable"})
        rows = [["Variable", "n", "Moyenne", "Écart-type", "Min", "25 %", "50 %", "75 %", "Max"]]
        for _, r in d.iterrows():
            rows.append([r["variable"], f"{r['count']:.0f}", f"{r['mean']:.2f}", f"{r['std']:.2f}", f"{r['min']:.2f}",
                         f"{r['25%']:.2f}", f"{r['50%']:.2f}", f"{r['75%']:.2f}", f"{r['max']:.2f}"])
        story.append(_table(rows))

    if include_charts:
        story.append(Paragraph("3. Graphiques", st["h1"]))
        for title, png in make_chart_images(df):
            story += [Image(io.BytesIO(png), width=16.2 * cm, height=16.2 * cm * 0.36), Spacer(1, 6)]

    if predictions is not None or history is not None or prediction_metrics:
        story.append(Paragraph("4. Résultats de prédiction (modèle Spark existant)", st["h1"]))
        if prediction_metrics:
            m = prediction_metrics
            story.append(Paragraph(
                f"Comparaison réel / prédit sur {m['n']} lignes : RMSE = {m['rmse']:.2f} kWh, MAE = {m['mae']:.2f} kWh, "
                f"R² = {m['r2']:.4f}.", st["body"]))
        if history is not None and not history.empty:
            story += [Spacer(1, 4), Paragraph(f"Dernières prédictions enregistrées ({min(len(history), 15)} affichées) :", st["body"])]
            rows = [["Identifiant", "Date (UTC)", "Type", "Heure", "Temp.", "Préc. kWh", "Prédit kWh"]]
            for _, r in history.head(15).iterrows():
                rows.append([r["prediction_id"], r["created_at"], r["kind"], int(r["hour"]), f"{r['temperature']:.1f}",
                             f"{r['previous_consumption']:.1f}", f"{r['predicted_kwh']:.1f}"])
            story.append(_table(rows))
        elif predictions is not None and not predictions.empty:
            story.append(Paragraph(f"{len(predictions)} lignes prédites par le modèle.", st["body"]))

    if anomalies is not None:
        story.append(Paragraph("5. Consommations inhabituelles", st["h1"]))
        story.append(Paragraph(
            f"Méthode : {escape(anomaly_method)}. Il s'agit d'écarts statistiques par rapport à une référence ; ils ne "
            "constituent pas des pannes avérées. Nombre détecté : " + str(len(anomalies)) + ".", st["body"]))
        if not anomalies.empty:
            rows = [["Date et heure", "Observé", "Référence", "Écart", "Écart %", "Niveau"]]
            for _, r in anomalies.head(15).iterrows():
                rows.append([f"{r['timestamp']:%d/%m/%Y %H:%M}", f"{r['observed_kwh']:.1f}", f"{r['reference_kwh']:.1f}",
                             f"{r['deviation_kwh']:+.1f}", f"{r['deviation_pct']:+.1f}", r["level"]])
            story += [Spacer(1, 4), _table(rows)]

    if recommendations:
        story.append(Paragraph("6. Recommandations", st["h1"]))
        for i, rec in enumerate(recommendations, 1):
            story += [Paragraph(f"<b>{i}. {escape(rec['title'])}</b> <font color='{GREY}'>[{escape(rec['source'])}]</font>", st["body"]),
                      Paragraph(f"<i>Constat :</i> {escape(rec['evidence'])}", st["body"]),
                      Paragraph(f"<i>Action :</i> {escape(rec['action'])}", st["body"]), Spacer(1, 6)]

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(GREY))
        canvas.drawString(1.8 * cm, 1.0 * cm, "SmartEnergy AI — " + NOTICE)
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
