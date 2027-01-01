"""Phase 17: hex identifier strings must not parse as dimensions.

A dim_id like "6453e241" is valid float scientific notation; the
sanity walker fabricated a suspect dimension from it and blocked
VERIFIED nondeterministically (synthetic HB_03 churn).
"""
from app.services.dimension_sanity import sanitize_suggested_params


def test_hex_dim_id_is_not_a_suspect_dimension():
    clean, suspects, messages = sanitize_suggested_params({
        "length": 150.0,
        "feature_graph": {"features": [
            {"associated_dimensions": [{"dim_id": "6453e241",
                                        "value": 11.0}]}]},
    })
    assert suspects == []
    assert messages == []
    assert clean["feature_graph"]["features"][0][
        "associated_dimensions"][0]["dim_id"] == "6453e241"


def test_real_implausible_dimension_still_suspect():
    _, suspects, _ = sanitize_suggested_params({"length": 25400.0})
    assert suspects
