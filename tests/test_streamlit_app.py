"""Test 6 — fonctionnement complet de l'application Streamlit (vrai modèle Spark, vraie base temporaire)."""
import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest
from streamlit.testing.v1 import AppTest

from utils.helpers import PROJECT_ROOT, get_model_path

pytestmark = pytest.mark.skipif(not get_model_path().is_dir(), reason="Modèle absent (voir README).")
TIMEOUT = 240


def _run(page: str) -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "pages" / page), default_timeout=TIMEOUT).run()


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_dashboard_shows_model_status():
    at = _run("1_Dashboard.py")
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Model loaded" in html and "Spark version" in html and "Prediction engine" in html and "Opérationnel" in html


def test_prediction_page_generates_real_prediction():
    at = _run("2_AI_Prediction.py")
    assert not at.exception
    _button(at, "Generate Prediction").click().run()
    assert not at.exception and not at.error
    res = at.session_state["last_result"]
    assert res["predicted_kwh"] > 0 and len(res["prediction_id"]) == 12
    assert any("Consommation prédite" in m.value for m in at.markdown)


def test_prediction_page_rejects_nothing_silently():
    at = _run("2_AI_Prediction.py")
    at.session_state["pred_weekend"] = 1                         # incohérent avec day_of_week = 2
    at.run()
    assert any("Incohérence" in w.value for w in at.warning)


def test_simulator_runs_scenarios_on_model():
    at = _run("3_Energy_Simulator.py")
    assert not at.exception
    _button(at, "Lancer la simulation avec le modèle Spark").click().run()
    assert not at.exception and not at.error
    res = at.session_state["sim_result"]
    assert len(res) == 2 and res["predicted_kwh"].notna().all()


def test_other_pages_render():
    for page in ("4_Historical_Analytics.py", "5_Anomaly_Detection.py", "6_Recommendations.py", "7_Reports.py", "8_About.py"):
        at = _run(page)
        assert not at.exception, f"{page}: {at.exception}"


def test_reports_page_builds_pdf():
    at = _run("7_Reports.py")
    _button(at, "Générer le rapport PDF").click().run()
    assert not at.exception and not at.error
    assert at.session_state["report_pdf"][:4] == b"%PDF"


def test_full_app_server_starts():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app.py"), "--server.headless", "true",
                             "--server.port", str(port), "--browser.gatherUsageStats", "false"],
                            cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy())
    try:
        ok = False
        for _ in range(60):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2).read() == b"ok":
                    ok = True
                    break
            except Exception:
                time.sleep(1)
        assert ok, "Le serveur Streamlit n'a pas démarré"
        assert b"<html" in urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().lower()
    finally:
        proc.terminate()
        proc.wait(timeout=20)
