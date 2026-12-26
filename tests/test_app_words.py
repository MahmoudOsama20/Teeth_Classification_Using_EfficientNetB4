import re

import numpy as np
import pytest

from oralcls import app_words as words
from oralcls import safety
from oralcls.constants import CLASS_NAMES, NUM_CLASSES

ARABIC = re.compile("[\u0600-\u06ff]")


def sure_of(code, much=0.9):
    chances = np.full(NUM_CLASSES, (1 - much) / (NUM_CLASSES - 1))
    chances[CLASS_NAMES.index(code)] = much
    return chances


def test_both_languages_have_all_words():
    for table in (words.PAGE, words.PROBLEMS, words.NAMES, words.ANSWERS):
        assert set(table) == set(words.LANGUAGES)
        assert set(table["en"]) == set(table["ar"])
        assert all(table["ar"].values()) and all(table["en"].values())
    assert set(words.NAMES["ar"]) == set(CLASS_NAMES)
    assert len(words.HOW_GOOD["en"]) == len(words.HOW_GOOD["ar"])


def test_the_arabic_words_are_arabic_and_the_english_ones_are_not():
    for name, text in words.PAGE["ar"].items():
        assert bool(ARABIC.search(text)) == (name != "other language"), name
    for name, text in words.PAGE["en"].items():
        assert bool(ARABIC.search(text)) == (name == "other language"), name
    for name, answer in words.ANSWERS["ar"].items():
        assert ARABIC.search(answer.title) and ARABIC.search(answer.text), name


def test_every_answer_has_the_same_numbers_and_page_in_both_languages():
    # Arabic has a word of its own for "a week or two" and for "2 or 3 weeks".
    own_words = {"Gum": {"2"}}
    for name, english in words.ANSWERS["en"].items():
        arabic = words.ANSWERS["ar"][name]
        numbers = set(re.findall(r"\d+", english.text)) - own_words.get(name, set())
        if name == "OT":
            assert "a week" in english.text and "أسبوع" in arabic.text
        assert numbers == set(re.findall(r"\d+", arabic.text)), name
        assert english.source == arabic.source, name


@pytest.mark.parametrize("outcome", [o for o in safety.OUTCOMES if o != "answer"])
def test_the_english_words_are_those_of_the_tested_code(outcome):
    chances = np.array([0.4, 0.3, 0, 0.1, 0.1, 0.1, 0])
    assert words.words_for(outcome, chances, "en") == safety.words_for(outcome, chances)


@pytest.mark.parametrize("code", [c for c in CLASS_NAMES if c not in ("MC", "OC")])
def test_the_name_of_a_disease_comes_from_the_likeliest_class(code):
    chances = sure_of(code)
    assert words.words_for("answer", chances, "en") == safety.words_for("answer", chances)
    assert words.words_for("answer", chances, "ar") == words.ANSWERS["ar"][code]


def test_could_be_in_both_languages():
    chances = np.array([0.4, 0.3, 0, 0.1, 0.2, 0, 0])
    assert words.could_be(chances, "en") == safety.could_be(chances)
    assert words.could_be(chances, "ar") == "قرحة قلاعية، قرحة البرد (الهربس) أو سرطان"
    assert words.could_be(sure_of("OT"), "ar") == "فطريات الفم"


def test_shares_count_both_kinds_of_cancer_together():
    chances = np.array([0.35, 0.05, 0.05, 0.2, 0.2, 0.1, 0.05])
    rows = words.shares(chances, "en")
    assert rows[0] == ("cancer", pytest.approx(0.4))
    assert len(rows) == 6 and sum(share for _, share in rows) == pytest.approx(1)


def test_a_small_share_is_not_shown_as_nothing():
    html = words.shares_html(sure_of("CaS", 0.99), "en")
    assert "0%<" not in html.replace("99%", "") and "&lt;1%" in html


@pytest.mark.parametrize("language", words.LANGUAGES)
def test_the_warning_is_the_first_thing_on_the_card(language):
    title = words.ANSWERS[language]["cancer"].title
    card = words.answer_html("cancer", sure_of("MC"), language, strange=True, shows="CaS")
    text = re.sub("<[^>]+>", "", card)
    assert text.startswith(title)
    assert "alarm" in card
    assert card.index(title) < card.index('class="remark"')


def test_a_remark_changes_nothing_else():
    chances = sure_of("MC")
    plain = words.answer_html("cancer", chances, "en")
    strange = words.answer_html("cancer", chances, "en", strange=True)
    remark = f'<p class="remark">{words.escape(words.PAGE["en"]["strange"])}</p>'
    assert strange.replace(remark, "") == plain and remark in strange


def test_other_answers_do_not_look_like_an_alarm():
    assert "alarm" not in words.answer_html("answer", sure_of("CaS"), "en")
    assert "alarm" not in words.answer_html(words.NOTHING_SEEN, None, "en")


def test_people_who_see_nothing_get_no_disease():
    for language in words.LANGUAGES:
        text = words.answer_html(words.NOTHING_SEEN, None, language)
        assert not any(name in text for name in words.NAMES[language].values())


def test_the_direction_of_the_text():
    assert 'dir="rtl"' in words.how_good_html("ar") and 'dir="ltr"' in words.how_good_html("en")


@pytest.mark.parametrize("language", words.LANGUAGES)
def test_a_page_on_the_internet_says_where_photos_go(language):
    here, online = (words.bottom_html(language, online) for online in (False, True))
    assert "Hugging Face" in online and "Hugging Face" not in here
    for text in here, online:
        assert "15" in text and words.PROJECT in text
        assert words.escape(words.PAGE[language]["not a diagnosis"]) in text


def test_credits_name_everybody_and_escape():
    examples = [
        {"author": "A <b>", "licence": "Public domain", "page": "https://a"},
        {"author": "B", "licence": "CC BY", "licence_page": "https://l", "page": "https://b"},
    ]
    html = words.credits_html(examples, "en")
    assert "A &lt;b&gt;" in html and "https://l" in html and "public domain" in html
    assert "ملكية عامة" in words.credits_html(examples, "ar")
