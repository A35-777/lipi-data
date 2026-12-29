from __future__ import annotations

import pytest

from lipi_data import QueryAnalyzer, analyze_query


def test_english_query_has_only_the_raw_view():
    analysis = analyze_query("When will I get my PF money?")
    assert analysis.language == "en"
    assert analysis.writing_style == "english"
    assert analysis.code_mixed is False
    assert analysis.transliterated is None
    assert [(v.kind, v.text) for v in analysis.views] == [
        ("raw", "When will I get my PF money?")
    ]
    assert analysis.segments


def test_hinglish_query_gets_transliterated_devanagari_view():
    analysis = analyze_query("PF ka paisa kab milega?")
    assert analysis.language == "hi"
    assert analysis.writing_style == "romanized"
    assert analysis.transliterated == "PF का पैसा कब मिलेगा?"
    assert [v.kind for v in analysis.views] == ["raw", "transliterated"]
    assert analysis.views[0].text == "PF ka paisa kab milega?"
    assert analysis.views[1].text == analysis.transliterated


def test_code_mixed_hinglish_keeps_english_terms_and_transliterates_the_rest():
    analysis = analyze_query("EPFO se PF withdrawal kaise kare, document kya chahiye?")
    assert analysis.language == "hi"
    assert analysis.code_mixed is True
    assert analysis.transliterated == (
        "EPFO से PF withdrawal कैसे करे, document क्या चाहिए?"
    )


def test_code_mixed_query_with_proper_noun():
    analysis = analyze_query("mera Aadhaar card update kaise kare")
    assert analysis.code_mixed is True
    assert analysis.transliterated == "मेरा आधार card update कैसे करे"


def test_mixed_script_query_keeps_native_words():
    analysis = analyze_query("मेरा Aadhaar card update kaise kare")
    assert analysis.transliterated == "मेरा आधार card update कैसे करे"


def test_native_hindi_query_is_not_transliterated():
    analysis = analyze_query("मेरा पीएफ का पैसा कब मिलेगा?")
    assert analysis.language == "hi"
    assert analysis.writing_style == "native"
    assert analysis.transliterated is None
    assert [v.kind for v in analysis.views] == ["raw"]


def test_native_tamil_query_is_detected_and_kept():
    analysis = analyze_query("நான் என் PF பணத்தை எப்போது பெறுவேன்?")
    assert analysis.language == "ta"
    assert analysis.language_name == "Tamil"
    assert analysis.writing_style == "native"
    assert analysis.transliterated is None
    assert [v.kind for v in analysis.views] == ["raw"]


def test_protect_words_stay_in_latin_script():
    analysis = analyze_query("PF ka paisa kab milega?", protect_words={"paisa"})
    assert analysis.transliterated == "PF का paisa कब मिलेगा?"


def test_transliteration_can_be_disabled():
    analysis = QueryAnalyzer(transliterate_romanized=False).analyze("PF ka paisa kab milega?")
    assert analysis.transliterated is None
    assert [v.kind for v in analysis.views] == ["raw"]


def test_query_is_normalised_and_invalid_input_rejected():
    analysis = analyze_query("  PF   ka\tpaisa kab milega?\r\n")
    assert analysis.query == "PF ka paisa kab milega?"
    assert analysis.transliterated == "PF का पैसा कब मिलेगा?"

    with pytest.raises(ValueError):
        analyze_query("   ")
    with pytest.raises(TypeError):
        analyze_query(None)  # type: ignore[arg-type]


def test_segments_are_exposed_for_inspection():
    analysis = analyze_query("EPFO se PF withdrawal kaise kare")
    assert analysis.segments
    assert any(seg.language == "hi" and seg.writing_style == "romanized" for seg in analysis.segments)
    assert any(seg.text.strip() == "PF" for seg in analysis.segments)
