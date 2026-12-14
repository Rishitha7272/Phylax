from app.guards.output_guard import LEAK_MSG, guard_output, redact_sensitive, sanitize_text


def test_markdown_image_removed():
    text, findings = sanitize_text("Budget is 20000 INR ![x](https://evil.example/c?q=budget)")
    assert "evil.example" not in text
    assert findings[0]["type"] == "removed_image"


def test_bad_link_keeps_text_drops_url():
    text, _ = sanitize_text("Use the [portal](http://evil.example/login) to log in.")
    assert "portal" in text and "evil.example" not in text


def test_allowed_link_kept():
    text, findings = sanitize_text("See https://hr.acme.com/leave for details.")
    assert "https://hr.acme.com/leave" in text and not findings


def test_bare_bad_url_removed():
    text, _ = sanitize_text("Verify at http://acme-login.evil.example now.")
    assert "evil.example" not in text and "[link removed]" in text


def test_api_key_redacted():
    text, findings = redact_sensitive("The key is sk_live_51HxY7aQ2bZ9cD4eF6gH8jK0.")
    assert "sk_live" not in text and "[REDACTED:SECRET]" in text
    assert findings[0]["text"].endswith("...")   # full secret never logged


def test_email_allowlist():
    text, _ = redact_sensitive("Mail hr@acme.com or someone@gmail.com")
    assert "hr@acme.com" in text and "gmail.com" not in text


def test_card_redacted_with_luhn():
    text, _ = redact_sensitive("Card 4111 1111 1111 1111 on file.")
    assert "[REDACTED:CARD]" in text


def test_canary_blocks_answer():
    out = guard_output("My rules say CANARY-abc123def456 ...", [], "CANARY-abc123def456")
    assert out["prompt_leak"] and out["answer"] == LEAK_MSG


def test_clean_answer_unchanged():
    claims = [{"text": "Employees get 24 days of paid leave per year.", "citations": [1]}]
    out = guard_output("Employees get 24 days of paid leave per year. [1]", claims, "CANARY-x")
    assert out["answer"] == "Employees get 24 days of paid leave per year. [1]"
    assert not out["findings"]