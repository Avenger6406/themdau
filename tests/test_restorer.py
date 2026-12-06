import numpy as np

from themdau.restorer import Restorer, Vocabulary


def vocab(window: int = 48) -> Vocabulary:
    inputs = ["<pad>", "<unk>", "ma", "toi", "di", "hoc"]
    forms = [[], [], ["mà", "ma", "má"], ["tôi"], ["đi"], ["học", "hóc"]]
    return Vocabulary(inputs, forms, window, {w: i for i, w in enumerate(inputs)})


def prefer(choice: dict[str, int]) -> object:
    """A fake model: for each input id, all probability on one candidate."""

    def score(ids: np.ndarray) -> np.ndarray:
        out = np.zeros((len(ids), 16))
        for t, i in enumerate(ids):
            out[t, choice.get(int(i), 0)] = 1.0
        return out

    return score


def test_restores_case_punctuation_and_leaves_unknown_words() -> None:
    restorer = Restorer(vocab(), prefer({}))  # type: ignore[arg-type]
    result = restorer.restore("Toi di hoc, FPT!")
    assert result.text == "Tôi đi học, FPT!"
    assert [w.restored for w in result.words] == ["Tôi", "đi", "học", "FPT"]


def test_words_typed_with_marks_are_kept() -> None:
    restorer = Restorer(vocab(), prefer({}))  # type: ignore[arg-type]
    assert restorer.restore("toi đi hóc").text == "tôi đi hóc"


def test_only_ambiguous_words_carry_a_confidence_and_alternatives() -> None:
    restorer = Restorer(vocab(), prefer({2: 1}))  # type: ignore[arg-type]
    ma, toi = restorer.restore("ma toi").words
    assert ma.restored == "ma" and ma.confidence == 1.0
    assert ma.alternatives[0][0] == "ma"
    assert toi.confidence is None and toi.alternatives == []


def test_long_text_is_scored_in_sentence_and_window_sized_pieces() -> None:
    seen: list[int] = []

    def score(ids: np.ndarray) -> np.ndarray:
        seen.append(len(ids))
        return np.ones((len(ids), 16))

    restorer = Restorer(vocab(window=4), score)
    restorer.restore("toi di hoc. " + "ma " * 9)
    assert seen == [3, 4, 4, 1]


def chat_vocab() -> Vocabulary:
    inputs = ["<pad>", "<unk>", "khong", "biet", "nua", "nhu", "the", "nao", "qua", "an"]
    forms = [[], [], ["không"], ["biết"], ["nữa"], ["như"], ["thế"], ["nào"], ["quá", "qua"], ["ăn"]]
    return Vocabulary(inputs, forms, 48, {w: i for i, w in enumerate(inputs)})


def test_teencode_is_rewritten_before_marks_are_chosen() -> None:
    restorer = Restorer(chat_vocab(), prefer({}))  # type: ignore[arg-type]
    result = restorer.restore("Ko bik nua, an ntn?", teencode=True)
    assert result.text == "Không biết nữa, ăn như thế nào?"
    ko, bik, nua, an, ntn = result.words
    assert bik.restored == "biết" and bik.teencode
    assert (ko.original, ko.restored, ko.teencode) == ("Ko", "Không", True)
    assert ntn.restored == "như thế nào" and ntn.teencode
    assert not nua.teencode and not an.teencode


def test_listed_shorthand_is_not_second_guessed_by_the_model() -> None:
    vocab = Vocabulary(
        ["<pad>", "<unk>", "hom", "nay"], [[], [], ["hôm"], ["này", "nay"]], 48, {"hom": 2, "nay": 3}
    )
    restorer = Restorer(vocab, prefer({}))  # type: ignore[arg-type]  # would pick "này"
    assert restorer.restore("hnay", teencode=True).text == "hôm nay"
    assert restorer.restore("hom nay", teencode=True).text == "hôm này"  # typed in full: the model decides


def test_the_model_still_chooses_the_marks_of_a_rewritten_word() -> None:
    restorer = Restorer(chat_vocab(), prefer({8: 0}))  # type: ignore[arg-type]
    wa = restorer.restore("ngon wa", teencode=True).words[1]
    assert (wa.restored, wa.teencode, wa.confidence) == ("quá", True, 1.0)
    assert [form for form, _ in wa.alternatives] == ["quá", "qua"]


def test_teencode_is_off_by_default_and_numbers_are_not_teencode() -> None:
    restorer = Restorer(chat_vocab(), prefer({}))  # type: ignore[arg-type]
    assert restorer.restore("ko bik").text == "ko bik"
    assert restorer.restore("gia 5k ko", teencode=True).text == "gia 5k không"
    assert restorer.restore("j c d", teencode=True).text == "j c d"  # initials


def test_acronyms_are_kept_unless_everything_is_in_capitals() -> None:
    restorer = Restorer(vocab(), prefer({}))  # type: ignore[arg-type]
    assert restorer.restore("toi di hoc MA").text == "tôi đi học MA"
    assert restorer.restore("TOI DI HOC MA").text == "TÔI ĐI HỌC MÀ"
