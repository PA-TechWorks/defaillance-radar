from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

from defaillance import cli
from defaillance.config import charger, dossiers


def test_application(tmp_path, monkeypatch):
    d = dossiers(True, tmp_path / "travail")
    cli.demo(charger(), d)
    cli.publier(charger(), d, tmp_path)
    # Rien d'identifiant dans ce qui est publié
    assert {f.name for f in (tmp_path / "modele").iterdir()} == {
        "modeles.joblib",
        "resultats.joblib",
    }
    assert "siren" not in str(joblib.load(tmp_path / "modele" / "resultats.joblib")).lower()

    monkeypatch.setenv("DOSSIER_MODELE", str(tmp_path / "modele"))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=120).run()
    assert not app.exception
    avant = len(app.metric)

    app.button[0].click().run()  # calcul sur le bilan d'exemple
    assert not app.exception
    assert len(app.metric) == avant + 4

    sain = float(app.metric[0].value.rstrip(" %").replace(",", "."))
    app.selectbox(key="exemple").set_value("PME fragile").run()
    app.button[0].click().run()
    assert float(app.metric[0].value.rstrip(" %").replace(",", ".")) > sain

    app.number_input(key="dettes").set_value(5_000_000)
    app.button[0].click().run()
    assert len(app.error) == 1
