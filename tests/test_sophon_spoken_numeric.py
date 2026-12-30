import pytest

from training_suite.sophon_speech import SophonSpeech
from training_suite.sophon_spoken_numeric import spell_english_money_and_dates


pytest.importorskip("num2words")


def test_pronounces_complete_dollar_amounts_without_changing_units():
    text = "Fees are $1,825/month, $31.05, and $0.80. The adjustment was −$1.01."
    assert spell_english_money_and_dates(text) == (
        "Fees are one thousand eight hundred twenty-five dollars per month, "
        "thirty-one dollars and five cents, and eighty cents. The adjustment was minus one dollar and one cent."
    )
    assert spell_english_money_and_dates("Budget $1,500–$1,950. Pay $1.50/hour or $0.") == (
        "Budget one thousand five hundred dollars–one thousand nine hundred fifty dollars. "
        "Pay one dollar and fifty cents per hour or zero dollars."
    )


def test_pronounces_valid_named_dates_and_keeps_literal_identifiers():
    text = "It opens March 11, 2034 and closes 29th February 2028. The record date is 24 October 1996."
    assert spell_english_money_and_dates(text) == (
        "It opens March eleventh, twenty thirty-four and closes twenty-ninth of February twenty twenty-eight. "
        "The record date is twenty-fourth of October nineteen ninety-six."
    )
    unchanged = ("February 29, 2031; June 12st, 2034; May 2050; 4.21; ID2030-04-19; "
                 "https://example.net/item/$99; arg=$10; $2.50x; $2.51.1; $1,50; $2.345; $20/unknown.")
    assert spell_english_money_and_dates(unchanged) == unchanged


def test_renderer_formats_only_english_and_preserves_the_committed_prefix():
    worker = SophonSpeech("ws://127.0.0.1:19800/tts")
    sentence = "[breath] It costs $74.30 on September 12, 2040."
    expected = "[breath] It costs seventy-four dollars and thirty cents on September twelfth, twenty forty."
    assert worker._prepare_text(sentence, "en") == (expected, "en")
    assert worker._prepare_text(sentence + " Keep code APT19.", "en") == (expected + " Keep code APT19.", "en")
    assert worker._prepare_text(sentence, "ja") == (sentence, "ja")


def test_renderer_spells_standalone_large_counts_and_keeps_structured_numbers():
    worker = SophonSpeech("ws://127.0.0.1:19800/tts")
    sentence = "The counts were 3,603,600 and +456789. It changed by −1,025."
    expected = ("The counts were three million six hundred three thousand six hundred and "
                "plus four hundred fifty-six thousand seven hundred eighty-nine. "
                "It changed by minus one thousand twenty-five.")
    technical = " Version 123456.7, asset ID-123456, path /123456, decimal 1,234.5."
    assert worker._prepare_text(sentence + technical, "en") == (expected + technical, "en")
    assert worker._prepare_text(sentence, "ja") == (sentence, "ja")
    assert worker._prepare_text("Multiplying 845 by 6200.", "en") == (
        "Multiplying eight hundred forty-five by six thousand two hundred.", "en",
    )
    assert worker._prepare_text("The current census count: 5,817,429.", "en") == (
        "The current census count:\nfive million eight hundred seventeen thousand four hundred twenty-nine.", "en",
    )
