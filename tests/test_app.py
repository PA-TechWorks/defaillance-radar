from pathlib import Path

from streamlit.testing.v1 import AppTest

from defaillance import cli
from defaillance.config import charger, dossiers


def test_application():
    cli.demo(charger(), dossiers(True))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=120).run()
    assert not app.exception
    avant = len(app.metric)

    app.button[0].click().run()  # calcul sur le bilan d'exemple
    assert not app.exception
    assert len(app.metric) == avant + 4

    app.number_input(key="dettes").set_value(5_000_000)
    app.button[0].click().run()
    assert len(app.error) == 1
