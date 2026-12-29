from __future__ import annotations

import pytest

from lipi_data.transliterate import (
    LANGUAGE_TO_SCHEME,
    roman_to_itrans,
    supported_transliteration_languages,
    transliterate_text,
)


def test_hinglish_function_words_are_converted_to_devanagari():
    assert transliterate_text("ka paisa kab milega", "hi") == "का पैसा कब मिलेगा"
    assert transliterate_text("mera naam kya hai", "hi") == "मेरा नाम क्या है"
    assert transliterate_text("kaise kare chahiye nahi", "hi") == "कैसे करे चाहिए नहीं"
    assert transliterate_text("karein karen", "hi") == "करें करें"


def test_acronyms_and_english_words_stay_untouched():
    out = transliterate_text("EPFO se PF withdrawal kaise kare", "hi")
    assert out == "EPFO से PF withdrawal कैसे करे"
    out = transliterate_text("mera Aadhaar card update kaise kare", "hi")
    assert out == "मेरा आधार card update कैसे करे"


def test_sentence_initial_capitalised_hinglish_is_converted():
    assert transliterate_text("Mera paisa kab milega?", "hi", at_sentence_start=True) == "मेरा पैसा कब मिलेगा?"
    # Sentence-initial capitalised lexicon words convert either way.
    assert transliterate_text("Mera paisa kab milega?", "hi") == "मेरा पैसा कब मिलेगा?"
    # A mid-sentence capitalised non-lexicon word is treated as a proper noun.
    assert transliterate_text("mujhe Yahoo nahi chahiye", "hi") == "मुझे Yahoo नहीं चाहिए"


def test_protect_words_are_respected():
    out = transliterate_text("PF ka paisa kab milega", "hi", protect_words={"paisa", "milega"})
    assert out == "PF का paisa कब milega"


def test_lexicon_only_mode_converts_only_known_words():
    assert transliterate_text("main PF ka status", "hi", lexicon_only=True) == "मैं PF का status"
    assert transliterate_text("withdrawal status check", "hi", lexicon_only=True) == "withdrawal status check"


def test_other_target_scripts_produce_native_script():
    tamil = transliterate_text("kaise kare", "ta")
    assert any("\u0b80" <= ch <= "\u0bff" for ch in tamil)
    bengali = transliterate_text("kemon acho", "bn")
    assert any("\u0980" <= ch <= "\u09ff" for ch in bengali)
    gujarati = transliterate_text("kaise kare", "gu")
    assert any("\u0a80" <= ch <= "\u0aff" for ch in gujarati)


def test_unknown_language_or_empty_text_is_returned_unchanged():
    assert transliterate_text("mera naam", "ur") == "mera naam"
    assert transliterate_text("", "hi") == ""
    assert transliterate_text("12345 !!!", "hi") == "12345 !!!"


def test_language_to_scheme_contains_major_indic_languages():
    for code in ("hi", "mr", "ta", "te", "kn", "ml", "bn", "as", "gu", "pa", "or"):
        assert code in LANGUAGE_TO_SCHEME
    assert "hi" in supported_transliteration_languages()


def test_roman_to_itrans_handles_final_vowels_and_aung():
    assert roman_to_itrans("mera") == "merA"
    assert roman_to_itrans("nahi") == "nahI"
    assert roman_to_itrans("karein") == "kareM"
    assert roman_to_itrans("jaunga") == "jAU.ngA"
    assert roman_to_itrans("kuchh") == "kuC"


def test_transliteration_never_raises_on_odd_input():
    for sample in ["a", "zzz", "qwerty", "x--y", "don't", "123abc", "A", "ß"]:
        transliterate_text(sample, "hi")
