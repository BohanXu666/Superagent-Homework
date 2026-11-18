from superagent.execution.api_feedback import api_hint


def test_repair_feedback_uses_installed_api_and_identifies_invalid_keyword():
    hint = api_hint("from sklearn.calibration import CalibratedClassifierCV\n",
                    "TypeError: CalibratedClassifierCV.__init__() got an unexpected keyword argument 'random_state'")
    assert hint["callable"] == "sklearn.calibration.CalibratedClassifierCV"
    assert "random_state" not in hint["installed_signature"]
    assert "estimator" in hint["installed_signature"]


def test_custom_names_are_not_dynamically_imported():
    assert api_hint("class Custom: pass", "TypeError: Custom.__init__() got an unexpected keyword argument 'x'") is None
