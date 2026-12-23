from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

from defaillance import cli, fec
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
    app.button[0].click().run()  # calcul sur le bilan d'exemple
    assert not app.exception
    sain = _pourcentage(app)
    app.selectbox(key="exemple").set_value("PME fragile").run()
    app.button[0].click().run()
    assert _pourcentage(app) > sain
    app.slider[0].set_value(30).run()  # scénario : baisse du CA
    assert not app.exception and not app.error

    app.number_input(key="dettes").set_value(5_000_000)
    app.button[0].click().run()
    assert len(app.error) == 1

    app.radio(key="source").set_value("Import d'un FEC").run()
    assert not app.exception
    app.file_uploader(key="fec").upload("fec.txt", fec.exemple(), "text/plain").run()
    next(b for b in app.button if b.label == "Analyser le FEC").click().run()
    assert not app.exception and not app.error
    assert any(s.value == "Contrôles du FEC" for s in app.subheader)


def _pourcentage(app):
    return float(app.metric[0].value.rstrip(" %").replace(",", "."))
