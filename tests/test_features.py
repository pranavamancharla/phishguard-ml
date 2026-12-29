"""Tests for feature extraction and data cleaning."""

import socket

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import clean_dataset, load_raw_dataset, split_by_domain
from src.feature_extraction import (
    FEATURE_NAMES,
    InvalidURLError,
    extract_feature_frame,
    extract_features,
    parse_url,
    split_domain,
    validate_for_scanning,
)


def test_at_least_20_numeric_features():
    features = extract_features("https://example.com/a?b=1")
    assert len(FEATURE_NAMES) >= 20
    assert list(features) == FEATURE_NAMES
    assert all(np.isfinite(value) for value in features.values())


def test_counts_are_correct():
    features = extract_features("http://my-shop.example.com/a_b/c?x=1&y=2")
    expected = {"hostname_length": 19, "num_dots": 2, "num_hyphens": 1, "num_underscores": 1,
                "num_slashes": 2, "num_question_marks": 1, "num_equal_signs": 2,
                "num_ampersands": 1, "num_digits": 2, "path_depth": 2, "num_subdomains": 1}
    assert {name: features[name] for name in expected} == expected


@pytest.mark.parametrize(("feature", "url", "expected"), [
    ("has_ip_address", "http://192.168.0.1/login", 1),
    ("has_ip_address", "http://[2001:db8::1]/", 1),
    ("has_ip_address", "http://2130706433/", 1),
    ("has_ip_address", "http://example.com/192.168.0.1", 0),
    ("has_https", "https://example.com", 1),
    ("has_https", "http://https-example.com", 0),
    ("is_shortened", "https://bit.ly/abc", 1),
    ("is_shortened", "https://notbit.ly/abc", 0),
    ("has_at_symbol", "http://google.com@evil.example/", 1),
    ("has_suspicious_port", "http://example.com:8081/", 1),
    ("has_suspicious_port", "https://example.com:443/", 0),
    ("has_suspicious_port", "http://example.com:99999999/", 1),
    ("has_suspicious_port", "http://example.com:abc/", 1),
    ("has_url_encoding", "http://example.com/a%20b", 1),
    ("has_hex_string", "http://example.com/5885d80a13c0db1f8e26", 1),
    ("has_hex_string", "http://example.com/decade", 0),
    ("has_punycode", "http://xn--pypal-4ve.com", 1),
    ("has_suspicious_tld", "http://example.tk", 1),
    ("has_suspicious_pattern", "http://a.example/?u=http://b.example", 1),
    ("has_suspicious_pattern", "http://paypal.com.example.net/", 1),
    ("has_suspicious_pattern", "https://www.example.com/about", 0),
    ("suspicious_word_in_host", "http://secure-login.example/", 1),
    ("num_suspicious_words", "http://example.com/login/verify", 2),
])
def test_individual_features(feature, url, expected):
    assert extract_features(url)[feature] == expected


def test_scheme_www_and_final_slash_do_not_change_structure():
    variants = ["example.com", "http://example.com/", "https://www.example.com", "HTTPS://WWW.EXAMPLE.COM/"]
    frame = extract_feature_frame(variants).drop(columns="has_https")
    assert len(frame.drop_duplicates()) == 1


@pytest.mark.parametrize("value", [None, float("nan"), 42, "", "   ", "http://", "https:///path",
                                   "javascript:alert(1)", "mailto:a@example.com", "x" * 10_001])
def test_unusable_values_raise_a_clear_error(value):
    with pytest.raises(InvalidURLError):
        extract_features(value)


@pytest.mark.parametrize("url", ["http://[::1", "http://a]b.com/x", "http://%zz.com/%", "http://ex\x00ample.com",
                                 "http://例え.jp/ログイン", "http://a..b.com//", "http://user:pw@host.com:80:80/"])
def test_malformed_urls_do_not_crash(url):
    assert len(extract_features(url)) == len(FEATURE_NAMES)


@pytest.mark.parametrize("text", ["hello", "not a url", "localhost", "http://exa mple.com"])
def test_scanner_rejects_text_that_is_not_an_address(text):
    with pytest.raises(InvalidURLError):
        validate_for_scanning(text)


def test_split_domain():
    assert split_domain("login.mail.example.co.in") == (2, "example.co.in")
    assert split_domain("example.com") == (0, "example.com")
    assert split_domain("10.0.0.1") == (0, "10.0.0.1")


def test_no_network_access(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("feature extraction tried to use the network")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    assert extract_features("http://example.com/login")["num_suspicious_words"] == 1


def test_loading_handles_blank_and_space_separated_lines(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("legitimate\thttp://a.com\n\nphishing    http://b.com/x\n", encoding="utf-8")
    raw = load_raw_dataset([file])
    assert raw["label"].isna().sum() == 1
    assert raw["url"].dropna().tolist() == ["http://a.com", "http://b.com/x"]


def test_cleaning_removes_missing_duplicate_and_conflicting_rows():
    raw = pd.DataFrame([
        ("legitimate", "http://a.com/x"), ("legitimate", "https://www.a.com/x"),  # duplicates
        ("legitimate", "http://b.com/x"), ("phishing", "http://b.com/x"),  # conflicting labels
        (None, "http://c.com"), ("phishing", None), ("unknown", "http://d.com"),
        ("phishing", "http://"), ("phishing", "http://e.com/login"),
    ], columns=["label", "url"])
    clean, counts = clean_dataset(raw)
    assert clean["url"].tolist() == ["http://a.com/x", "http://e.com/login"]
    assert clean["label"].tolist() == [0, 1]
    assert counts["conflicting_labels"] == 2 and counts["duplicates"] == 1


def test_split_keeps_websites_apart_and_classes_balanced():
    data = pd.DataFrame({
        "label": [0, 1] * 200,
        "domain": [f"site{(i // 2) % 80}-{i % 2}.com" for i in range(400)],
    })
    train, test = split_by_domain(data)
    assert set(train["domain"]).isdisjoint(test["domain"])
    assert len(train) + len(test) == 400
    assert abs(train["label"].mean() - test["label"].mean()) < 0.05


def test_parsed_query_and_path():
    parsed = parse_url("https://www.Example.com/Path?q=1#top")
    assert (parsed.hostname, parsed.path, parsed.query) == ("example.com", "/Path", "q=1")
