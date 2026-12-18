"""Moteur de recommandations : chaque conseil est justifié par une donnée observée ou une simulation du modèle.

Aucune économie financière n'est estimée sans tarif fourni par l'utilisateur.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from services import analytics_service as an
from services.anomaly_service import summarize
from utils.validators import TARGET_COL

SOURCE_DATA = "Données historiques"
SOURCE_SIM = "Simulation du modèle Spark"
SOURCE_ANOM = "Détection statistique"
SEVERITY_ORDER = {"important": 0, "attention": 1, "info": 2}


def _rec(rid, title, severity, evidence, action, source, metrics=None):
    return {"id": rid, "title": title, "severity": severity, "evidence": evidence, "action": action,
            "source": source, "metrics": metrics or {}}


def _hours_text(hours) -> str:
    return ", ".join(f"{int(h):02d} h" for h in sorted(hours))


def _peak_hours(df: pd.DataFrame) -> list:
    by_hour = an.mean_by(df, "_hour")
    overall = df[TARGET_COL].mean()
    top = by_hour.sort_values("mean_kwh", ascending=False).head(3)
    top = top[top["mean_kwh"] >= overall * 1.10]
    if top.empty:
        return []
    rec_hours = top["key"].astype(int).tolist()
    mean_peak = float(top["mean_kwh"].mean())
    return [rec_hours, mean_peak, float(overall)]


def _heat_effect_same_hour(df: pd.DataFrame, hot=28.0, mild=(16.0, 24.0)):
    """Écart moyen hot vs mild à heure comparable (pondéré par le nombre de mesures chaudes par heure)."""
    if "temperature" not in df.columns:
        return None
    d = an.with_calendar(df)
    hot_df, mild_df = d[d["temperature"] >= hot], d[(d["temperature"] >= mild[0]) & (d["temperature"] < mild[1])]
    if len(hot_df) < 30 or len(mild_df) < 30:
        return None
    hot_m, mild_m = hot_df.groupby("_hour")[TARGET_COL].mean(), mild_df.groupby("_hour")[TARGET_COL].mean()
    n_hot = hot_df.groupby("_hour").size()
    common = hot_m.index.intersection(mild_m.index)
    if len(common) == 0:
        return None
    diff = (hot_m[common] - mild_m[common])
    weights = n_hot[common]
    abs_diff = float((diff * weights).sum() / weights.sum())
    rel = float(((diff / mild_m[common]) * weights).sum() / weights.sum() * 100.0)
    return {"abs_kwh": abs_diff, "rel_pct": rel, "n_hot": int(len(hot_df)), "n_mild": int(len(mild_df)), "hot": hot}


def build_recommendations(df: pd.DataFrame, anomalies: pd.DataFrame | None = None,
                          simulate: Callable[[list[dict]], pd.DataFrame] | None = None,
                          tariff_per_kwh: float | None = None, currency: str = "") -> list[dict]:
    """Construit les recommandations. `simulate` envoie des scénarios au modèle Spark (PredictionService)."""
    recs: list[dict] = []
    if df.empty or TARGET_COL not in df.columns:
        return recs
    overall = float(df[TARGET_COL].mean())

    # 1) Heures de pointe (données)
    peak = _peak_hours(df)
    if peak:
        hours, mean_peak, _ = peak
        pct = (mean_peak / overall - 1) * 100
        recs.append(_rec(
            "peak_hours", "Réduire ou décaler les usages pendant les heures de pointe",
            "important" if pct >= 20 else "attention",
            f"Aux heures {_hours_text(hours)}, la consommation moyenne est de {mean_peak:.0f} kWh, soit "
            f"{pct:+.1f} % par rapport à la moyenne générale ({overall:.0f} kWh).",
            "Décaler hors de ces heures les usages flexibles (lave-linge, chauffe-eau, recharge, process non critiques).",
            SOURCE_DATA, {"hours": hours, "peak_mean_kwh": mean_peak, "overall_kwh": overall}))

    # 2) Effet de la chaleur (données, à heure comparable)
    heat = _heat_effect_same_hour(df)
    if heat and heat["rel_pct"] >= 3:
        recs.append(_rec(
            "heat_observed", "Maîtriser la consommation lors des épisodes de chaleur",
            "important" if heat["rel_pct"] >= 10 else "attention",
            f"À heure comparable, la consommation est en moyenne de {heat['abs_kwh']:+.1f} kWh "
            f"({heat['rel_pct']:+.1f} %) lorsque la température dépasse {heat['hot']:.0f} °C, par rapport à "
            f"16-24 °C ({heat['n_hot']} mesures chaudes, {heat['n_mild']} mesures tempérées).",
            "Vérifier le réglage et l'entretien de la climatisation, limiter les apports de chaleur (protections solaires, "
            "isolation) et prévoir un pilotage de la charge les jours chauds.",
            SOURCE_DATA, heat))

    # 3) Simulation avec le vrai modèle : 20 °C vs 30 °C en heure de pointe, jour ouvré
    if simulate is not None and peak:
        try:
            ref_hour = int(peak[0][0])
            d = an.with_calendar(df)
            prev = float(d.loc[d["_hour"] == ref_hour, TARGET_COL].mean())
            hum = float(df["humidity"].median()) if "humidity" in df.columns else 60.0
            month = int(d.groupby("_month")[TARGET_COL].mean().idxmax())  # mois le plus consommateur
            base = {"hour": ref_hour, "day_of_week": 2, "month": month, "humidity": hum, "is_weekend": 0,
                    "is_holiday": 0, "previous_consumption": prev}
            scen = simulate([{**base, "temperature": 20.0, "name": "20 °C"},
                             {**base, "temperature": 30.0, "name": "30 °C"}])
            delta = float(scen["delta_kwh"].iloc[1])
            p20, p30 = float(scen["predicted_kwh"].iloc[0]), float(scen["predicted_kwh"].iloc[1])
            cost = ""
            if tariff_per_kwh:
                cost = (f" Avec le tarif saisi ({tariff_per_kwh:g} {currency}/kWh), cela représente "
                        f"{delta * tariff_per_kwh:+.2f} {currency} par heure concernée.")
            recs.append(_rec(
                "heat_simulation", "Impact simulé de la température sur l'heure de pointe",
                "attention" if delta > 1 else "info",
                f"Simulation du modèle Spark ({ref_hour:02d} h, mercredi, mois {month}, humidité {hum:.0f} %, "
                f"consommation précédente fixée à {prev:.0f} kWh) : {p20:.1f} kWh à 20 °C contre {p30:.1f} kWh à 30 °C, "
                f"soit {delta:+.1f} kWh ({scen['delta_pct'].iloc[1]:+.1f} %).{cost}",
                "Utiliser le simulateur pour tester d'autres conditions ; la consommation précédente étant fixée, "
                "l'effet isolé de la température est celui appris par le modèle.",
                SOURCE_SIM, {"p20": p20, "p30": p30, "delta_kwh": delta}))
        except Exception as exc:  # simulation indisponible : on l'indique sans inventer de résultat
            recs.append(_rec("heat_simulation_unavailable", "Simulation du modèle indisponible", "info",
                             f"La simulation n'a pas pu être exécutée ({type(exc).__name__}).",
                             "Vérifier le statut du modèle dans le tableau de bord.", SOURCE_SIM))

    # 4) Semaine / week-end (données)
    wk = an.weekday_vs_weekend(df)
    if wk:
        if abs(wk["diff_pct"]) >= 3:
            recs.append(_rec(
                "weekday_weekend", "Cibler les jours ouvrés pour les économies d'énergie", "attention",
                f"La consommation moyenne est de {wk['weekday_kwh']:.0f} kWh en semaine contre {wk['weekend_kwh']:.0f} kWh "
                f"le week-end ({wk['diff_pct']:+.1f} % le week-end).",
                "Examiner les usages propres aux jours ouvrés et vérifier que les équipements non essentiels sont bien "
                "arrêtés ou en veille hors des horaires d'activité.", SOURCE_DATA, wk))
        else:
            recs.append(_rec("weekday_weekend", "Profil semaine / week-end homogène", "info",
                             f"L'écart entre semaine et week-end est faible ({wk['diff_pct']:+.1f} %).",
                             "Pas de levier spécifique lié au type de jour ; privilégier l'analyse horaire.",
                             SOURCE_DATA, wk))

    # 5) Saisonnalité (données)
    d = an.with_calendar(df)
    monthly = d.groupby("_month")[TARGET_COL].mean().dropna()
    if len(monthly) >= 6:
        hi, lo = int(monthly.idxmax()), int(monthly.idxmin())
        spread = (monthly.max() / monthly.min() - 1) * 100
        if spread >= 5:
            from utils.helpers import MONTH_NAMES_FR
            recs.append(_rec(
                "seasonality", "Anticiper les mois de forte consommation", "info",
                f"Le mois le plus consommateur est {MONTH_NAMES_FR[hi - 1].lower()} ({monthly.max():.0f} kWh en moyenne), "
                f"le moins consommateur {MONTH_NAMES_FR[lo - 1].lower()} ({monthly.min():.0f} kWh) : écart de {spread:.1f} %.",
                "Planifier la maintenance et les actions d'efficacité avant la période de pointe saisonnière.",
                SOURCE_DATA, {"max_month": hi, "min_month": lo, "spread_pct": float(spread)}))

    # 6) Consommations inhabituelles (statistique)
    if anomalies is not None:
        s = summarize(anomalies, len(df))
        if s["count"] > 0:
            hours = ", ".join(f"{h:02d} h ({n})" for h, n in s["top_hours"])
            recs.append(_rec(
                "anomalies", "Examiner les périodes de consommation inhabituelle", "attention",
                f"{s['count']} mesures ({s['share_pct']:.2f} % de l'historique) s'écartent nettement du profil habituel ; "
                f"{s['high_share_pct']:.0f} % sont supérieures à la référence. Heures les plus concernées : {hours}.",
                "Rechercher une cause possible (événement, météo, erreur de mesure, équipement). Ce sont des écarts "
                "statistiques, pas des pannes avérées.", SOURCE_ANOM, s))

    if tariff_per_kwh is None:
        recs.append(_rec("no_tariff", "Estimation financière non disponible", "info",
                         "Aucun tarif électrique n'a été fourni : les gains sont exprimés en kWh uniquement.",
                         "Saisir un tarif dans la page Recommandations pour convertir les écarts simulés en coût.",
                         SOURCE_DATA))
    return sorted(recs, key=lambda r: SEVERITY_ORDER[r["severity"]])
