import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments/phosphor-prism/computer_use_eval"))
from build_dataset import corrected_typing  # noqa: E402

CASE = {"prompt": "Fill in the form with the name Felix Whitlock and the message see you Tuesday, then send it.",
        "checks": [["post", "/submit/write", {"name": "felix whitlock", "note": "Tuesday"}], ["used_screen"]]}


def typed(text):
    return ("<think></think><tool_call>\n<function=computer>\n<parameter=action>\ntype\n</parameter>\n"
            f"<parameter=text>\n{text}\n</parameter>\n</function>\n</tool_call>")


def test_a_misheard_name_is_replaced_by_the_spoken_value_in_the_prompts_casing():
    assert corrected_typing(typed("Filik Whitlock"), CASE) == typed("Felix Whitlock")


def test_text_already_holding_a_value_or_unrelated_text_is_left_alone():
    assert corrected_typing(typed("See you Tuesday."), CASE) is None
    assert corrected_typing(typed("hello"), CASE) is None


def test_clicks_and_cases_without_a_form_check_are_never_changed():
    click = "<tool_call>\n<function=computer>\n<parameter=action>\nleft_click\n</parameter>\n</function>\n</tool_call>"
    assert corrected_typing(click, CASE) is None
    assert corrected_typing(typed("Filik Whitlock"), {"prompt": "x", "checks": [["used_screen"]]}) is None


def test_a_form_value_matches_regardless_of_letter_case():
    from score import _request

    entry = {"method": "POST", "path": "/submit/write", "form": {"note": "see you tuesday"}, "query": {},
             "agent": "Mozilla/5.0 Firefox/130.0"}
    assert _request([entry], "POST", "/submit/write", {"note": "Tuesday"})
