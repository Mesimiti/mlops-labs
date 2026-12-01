from src.model_utils import predict_label


def test_predict_low():
    result = predict_label(3.0)
    assert result["label"] == "low"
    assert 0.0 <= result["prob_high"] < 0.5


def test_predict_high():
    result = predict_label(15.0)
    assert result["label"] == "high"
    assert 0.5 <= result["prob_high"] <= 1.0
