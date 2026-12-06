from themdau.text import has_diacritics, match_case, strip_diacritics, tokenize


def test_strip_diacritics_removes_every_vietnamese_mark_and_nothing_else() -> None:
    assert strip_diacritics("Tiếng Việt: Đà Nẵng, ĐẶNG, ỹ") == "Tieng Viet: Da Nang, DANG, y"
    assert strip_diacritics("café 2026!") == "cafe 2026!"


def test_tokenize_keeps_every_character() -> None:
    text = "Xin chào,  Hà Nội 2026!\nOK?"
    tokens = tokenize(text)
    assert "".join(t.text for t in tokens) == text
    assert [t.text for t in tokens if t.is_word] == ["Xin", "chào", "Hà", "Nội", "OK"]


def test_match_case_copies_capitals_letter_by_letter() -> None:
    assert match_case("ha", "hà") == "hà"
    assert match_case("Ha", "hà") == "Hà"
    assert match_case("HA", "hà") == "HÀ"
    assert match_case("hA", "hà") == "hÀ"


def test_has_diacritics() -> None:
    assert has_diacritics("được") and not has_diacritics("duoc")
