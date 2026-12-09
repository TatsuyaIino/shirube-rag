from shirube.textutil import char_bigrams, normalize, numbers_with_units, split_sentences, tokenize


def test_normalize_removes_thousands_commas_and_width():
    assert normalize("１２，０００円") == "12000円"
    assert normalize("12,000円") == "12000円"


def test_tokenize_keeps_ascii_words_and_makes_cjk_bigrams():
    toks = tokenize("VPNのE-809エラー")
    assert "vpn" in toks and "e-809" in toks
    assert "エラ" in toks and "ラー" in toks


def test_numbers_with_units_reads_kanji_units():
    assert "10000円" in numbers_with_units("1万円")
    assert "30000円" in numbers_with_units("3万円まで")
    assert "5営業日" in numbers_with_units("5営業日前まで")


def test_split_sentences_and_bigrams():
    assert split_sentences("Aです。Bです。\nC") == ["Aです。", "Bです。", "C"]
    assert char_bigrams("出張") == {"出張"}
