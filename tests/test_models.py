from fin_nlp.models import DictionaryModel


def test_dictionary_model():
    model = DictionaryModel()
    assert model.predict(["profit rose", "sales did not rise", "board met today"]) == ["positive", "negative", "neutral"]
