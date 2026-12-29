from app.services.rag_service import ask_question


def test_empty_question_is_rejected():
    try:
        ask_question("", {})
    except ValueError as error:
        assert "Question cannot be empty" in str(error)
    else:
        raise AssertionError("Empty question should have raised ValueError")