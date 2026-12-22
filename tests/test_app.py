import pytest
from streamlit.testing.v1 import AppTest

from config import SRC

pytestmark = pytest.mark.skipif(
    not (SRC / "outputs" / "models").exists() or not (SRC.parent / "data" / "data.txt").exists(),
    reason="needs the dataset and trained models",
)


def test_app_warns_for_a_worn_state_but_not_for_a_healthy_one():
    app = AppTest.from_file(str(SRC.parent / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) == 2
    assert len(app.warning) >= 1  # wear states are sorted, the first has the most worn compressor

    states = app.selectbox[1]
    states.select_index(len(states.options) - 1).run()
    assert not app.exception
    assert len(app.warning) == 0
