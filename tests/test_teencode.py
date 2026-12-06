import pytest

from themdau.teencode import rewrite

FORMS = {
    "qua": ["qua", "quả", "quá"],
    "quen": ["quen", "quên"],
    "phai": ["phải", "phai"],
    "gio": ["giờ", "gió"],
    "nha": ["nhà", "nha"],
    "di": ["đi", "di"],
    "luu": ["lưu"],
    "xoong": ["xoong"],
    "toi": ["tôi", "tới"],
    "fan": ["fan"],  # a loanword the model knows: not teencode for "phan"
    "qur": ["qur"],  # a foreign token: "wr" must not become it
}


def known(plain: str) -> list[str]:
    return FORMS.get(plain, [])


@pytest.mark.parametrize(
    ("typed", "standard"),
    [
        ("ko", "không"),
        ("Ko", "không"),  # the restorer copies the capital back
        ("k", "không"),
        ("dc", "được"),
        ("đc", "được"),
        ("ntn", "như thế nào"),
        ("mk", "mình"),
        ("thuiii", "thôi"),  # stretched, then shorthand
        ("nhaaaa", "nha"),
        ("quáaaa", "quá"),
        ("điiii", "đi"),
        ("wa", "qua"),  # the model then picks qua or quá
        ("wen", "quen"),  # w for qu
        ("fai", "phai"),
        ("jo", "gio"),
    ],
)
def test_chat_forms_become_standard_words(typed: str, standard: str) -> None:
    rewritten = rewrite(typed, known)
    assert rewritten is not None and rewritten[0] == standard


def test_listed_shorthand_is_final_and_the_rest_is_left_to_the_model() -> None:
    assert rewrite("hnay", known) == ("hôm nay", True)  # "nay" is not up for a vote
    assert rewrite("wa", known) == ("qua", False)  # qua or quá depends on the sentence
    assert rewrite("nhaaaa", known) == ("nha", False)


@pytest.mark.parametrize(
    "typed",
    [
        "KO",  # capitals: an acronym
        "DC",
        "K",  # vitamin K
        "toi",  # ordinary words
        "fan",  # a word the model knows, even if it starts like teencode
        "xoong",  # double letters that are Vietnamese
        "lưu",
        "hello",
        "boss",
        "hông",  # không, or the hip: too ambiguous to rewrite
        "lun",  # lùn, lún
        "www",  # consonants are not stretched vowels
        "viii",  # a Roman numeral
        "wr",  # would only make a foreign word
    ],
)
def test_ordinary_words_are_left_alone(typed: str) -> None:
    assert rewrite(typed, known) is None
