from echo.inference.api import key_matches, origin_allowed


def test_key_matches():
    assert key_matches(None, None)
    assert key_matches("anything", None)
    assert key_matches("abc", "abc")
    assert not key_matches("abd", "abc")
    assert not key_matches(None, "abc")


def test_origin_allowed():
    assert origin_allowed(None, "localhost:8000", ())
    assert origin_allowed("http://localhost:8000", "localhost:8000", ())
    assert not origin_allowed("https://evil.example", "localhost:8000", ())
    assert origin_allowed("https://evil.example", "localhost:8000", ("https://evil.example",))
