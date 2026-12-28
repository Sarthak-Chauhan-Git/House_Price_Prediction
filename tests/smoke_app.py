"""Run after python src/train.py to verify the actual Streamlit UI entry point."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
assert not app.exception, app.exception
app.button[0].click().run()
assert not app.exception, app.exception
assert any("Estimated median house value" in item.value for item in app.success)
print("Streamlit prediction smoke check passed.")
