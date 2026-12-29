from test_v05 import r


def test_count_requires_a_supported_subject(r):
    r.add_records([{"Month": "May", "Year": 2018, "Sales": 41}], "orders")
    x = r.ask("How many bridges were demolished last year?")
    assert not x.direct_answer and not x.verified
    assert r.ask("Count rows").direct_answer == "1"


def test_choose_root_over_implicit_array_position(r):
    r.add_records([{"Name": "Widget 5.0", "ref": 723, "parts.0.ref": 918}], "dataset")
    assert r.ask("Find ref for Widget 5.0").direct_answer == "723"
    assert r.ask("Find parts.0.ref for Widget 5.0").direct_answer == "918"


def test_actual_nested_array(r):
    r.add_records(
        [{"Name": "Fixture 6.0", "ref": 512, "parts": [{"ref": 241}]}], "assembly"
    )
    assert r.ask("Find ref for Fixture 6.0").direct_answer == "512"
    assert r.ask("Find parts.0.ref for Fixture 6.0").direct_answer == "241"


def test_unavailable_requested_path_never_uses_a_sibling(r):
    r.add_records(
        [{"Name": "Birch-North", "owner": {"key": "Birch", "group": "Horticulture"}}],
        "depot",
    )
    x = r.ask("Find owner.key for Birch-North")
    assert x.direct_answer in ("", "Birch")
