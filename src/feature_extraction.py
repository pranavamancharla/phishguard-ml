"""Turn a URL string into numbers a machine-learning model can use.

SAFETY: this module only reads the *text* of a URL. It never opens, resolves or
sends it anywhere, and it imports no networking library.

Two formatting details are normalised before anything is measured:

* the scheme (``http://`` / ``https://``)
* a leading ``www.``

``https://www.example.com/a`` and ``example.com/a`` therefore give the same
structural features. In public phishing datasets these two details mostly
reveal which crawler collected the URL, and a model would happily "cheat" with
them. HTTPS is still reported, as its own ``has_https`` feature.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

import pandas as pd

MAX_URL_LENGTH = 10_000
LONG_HOSTNAME_LENGTH = 30
STANDARD_PORTS = {80, 443}

SUSPICIOUS_WORDS = (
    "login", "logon", "signin", "verify", "verification", "account", "update",
    "secure", "security", "confirm", "password", "banking", "wallet", "billing",
    "invoice", "suspend", "unlock", "recover", "webscr", "authenticate",
)

SHORTENER_DOMAINS = frozenset({
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "cutt.ly", "rb.gy", "rebrand.ly", "shorturl.at",
    "tiny.cc", "lnkd.in", "s.id", "v.gd", "t.ly", "soo.gd", "clck.ru",
})

# TLDs that anti-abuse reports have often linked to disposable domains.
# This is a hint, not proof: plenty of honest sites use them.
SUSPICIOUS_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "work", "buzz", "icu",
    "cam", "rest", "click", "link", "surf", "monster", "cyou", "sbs",
})

# Common endings with two parts, so "shop.example.co.in" has ONE subdomain.
# A full solution would use the Public Suffix List; this covers the usual cases.
_SECOND_LEVEL = {"co", "com", "org", "net", "gov", "gob", "edu", "ac", "nic", "or", "ne", "go"}

# name -> pattern, searched in the normalised URL (no scheme, no "www.").
SUSPICIOUS_PATTERNS = {
    "another URL embedded inside": re.compile(r"https?(?::|%3a)", re.I),
    "double slash in the path": re.compile(r"/[^?#]*//"),
    "domain ending used inside the hostname": re.compile(r"^[^/?#]*\.(?:com|net|org)[.-][^/?#]*\."),
    "personal web directory (~)": re.compile(r"/~"),
    "misleading double file extension": re.compile(
        r"\.(?:pdf|docx?|xlsx?|jpe?g|png|html?)\.(?:exe|php|html?|js|zip|scr)\b", re.I
    ),
    "WordPress system folder": re.compile(r"/wp-(?:admin|includes|content)/", re.I),
}

_PERCENT_ENCODING = re.compile(r"%[0-9a-f]{2}", re.I)
# "0x1f4a", or 16+ hex characters in a row that include a digit.
_HEX_STRING = re.compile(r"0x[0-9a-f]+|(?=[a-f]*\d)[0-9a-f]{16,}", re.I)
_SCHEME = re.compile(r"^([a-z][a-z0-9+.-]*)://", re.I)
_NON_WEB_SCHEME = re.compile(r"^(javascript|data|mailto|tel|file|about|blob|sms):", re.I)
_HOSTNAME = re.compile(r"^[\w.-]+$")

# feature name -> description. This is the single source of truth for the
# feature list and its order; the app and the docs read it too.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    # URL structure
    "url_length": "Number of characters in the URL (without scheme and www.)",
    "hostname_length": "Number of characters in the hostname",
    "path_length": "Number of characters in the path",
    "query_length": "Number of characters after the '?'",
    "path_depth": "Number of folders/files in the path",
    "num_dots": "Number of dots",
    "num_hyphens": "Number of hyphens",
    "num_underscores": "Number of underscores",
    "num_slashes": "Number of slashes",
    "num_question_marks": "Number of question marks",
    "num_equal_signs": "Number of equal signs",
    "num_ampersands": "Number of ampersands",
    "num_digits": "Number of digits",
    "digit_ratio": "Share of characters that are digits",
    "num_special_chars": "Number of other special characters (such as % ~ ; , !)",
    # Domain characteristics
    "has_ip_address": "Uses an IP address instead of a domain name",
    "has_https": "Uses HTTPS (shown for information, not used by the models)",
    "num_subdomains": "Number of subdomains, www excluded (shown for information, not used by the models)",
    "hostname_hyphens": "Number of hyphens in the hostname",
    "hostname_digits": "Number of digits in the hostname",
    "hostname_entropy": "Randomness of the hostname's characters (Shannon entropy)",
    "has_long_hostname": f"Hostname is longer than {LONG_HOSTNAME_LENGTH} characters",
    "has_punycode": "Hostname uses punycode (xn--), possible look-alike letters",
    "has_suspicious_tld": "Ends in a TLD often linked to disposable domains",
    "is_shortened": "Uses a known URL shortening service",
    "has_suspicious_pattern": "Contains a suspicious pattern (e.g. an embedded URL)",
    # Additional features
    "has_at_symbol": "Contains an '@' symbol",
    "has_suspicious_port": "Uses an unusual or invalid port number",
    "has_url_encoding": "Contains percent-encoding such as %20",
    "has_hex_string": "Contains a long hexadecimal string or 0x value",
    "num_suspicious_words": "Number of words such as login, verify, account, update",
    "suspicious_word_in_host": "A suspicious word appears in the hostname",
}
FEATURE_NAMES: list[str] = list(FEATURE_DESCRIPTIONS)


class InvalidURLError(ValueError):
    """Raised when the input cannot be treated as a web URL."""


@dataclass(frozen=True)
class ParsedURL:
    """The parts of a URL after normalisation."""

    scheme: str
    hostname: str  # lower case, no leading "www."
    path: str
    query: str
    has_userinfo: bool
    bad_port: bool
    normalised: str  # everything except the scheme and "www."


def _split_authority(netloc: str) -> tuple[str, bool, bool]:
    """Split ``user@host:port`` into (hostname, has_userinfo, bad_port)."""
    userinfo, at_sign, host_port = netloc.rpartition("@")
    if host_port.startswith("["):  # IPv6, e.g. [2001:db8::1]:8080
        host, _, rest = host_port[1:].partition("]")
        port_text = rest.lstrip(":")
    else:
        host, _, port_text = host_port.partition(":")
    if not port_text:
        bad_port = False
    elif port_text.isascii() and port_text.isdigit():
        bad_port = len(port_text) > 5 or int(port_text) not in STANDARD_PORTS
    else:
        bad_port = True  # not a number at all: malformed
    return host.lower().rstrip("."), bool(at_sign or userinfo), bad_port


def parse_url(url: object) -> ParsedURL:
    """Parse ``url`` safely.

    Raises:
        InvalidURLError: if the value is missing, empty, or not a web URL.
    """
    if not isinstance(url, str):
        raise InvalidURLError("The URL is missing.")
    text = url.strip()
    if not text:
        raise InvalidURLError("The URL is empty.")
    if len(text) > MAX_URL_LENGTH:
        raise InvalidURLError(f"The URL is longer than {MAX_URL_LENGTH:,} characters.")
    if _NON_WEB_SCHEME.match(text):
        raise InvalidURLError("Only web addresses (http or https) can be analysed.")

    scheme_match = _SCHEME.match(text)
    if scheme_match is None:
        text = "http://" + text.lstrip("/")
        scheme = "http"
    else:
        scheme = scheme_match.group(1).lower()
        if scheme not in {"http", "https", "ftp"}:
            raise InvalidURLError("Only web addresses (http or https) can be analysed.")

    try:
        parts = urlsplit(text)
        netloc, path, query, fragment = parts.netloc, parts.path, parts.query, parts.fragment
    except ValueError:
        # urlsplit rejects some malformed URLs (e.g. an unclosed "["). They are
        # still worth scoring, so fall back to a simple manual split.
        rest = text.split("://", 1)[1]
        netloc = re.split(r"[/?#]", rest, maxsplit=1)[0]
        rest, _, fragment = rest[len(netloc):].partition("#")
        path, _, query = rest.partition("?")

    hostname, has_userinfo, bad_port = _split_authority(netloc)
    hostname = hostname.strip("[]")
    if hostname.startswith("www.") and hostname.count(".") >= 2:
        hostname = hostname[4:]
    if not hostname:
        raise InvalidURLError("No website name (hostname) was found in the URL.")

    if path == "/":
        path = ""  # "example.com/" and "example.com" are the same page
    normalised_netloc = re.sub(r"^www\.", "", netloc, flags=re.I)
    normalised = normalised_netloc + path
    if query:
        normalised += "?" + query
    if fragment:
        normalised += "#" + fragment
    return ParsedURL(scheme, hostname, path, query, has_userinfo, bad_port, normalised)


def is_ip_address(hostname: str) -> bool:
    """True for IPv4/IPv6 and for the disguised forms 0x7f000001 / 2130706433."""
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return bool(re.fullmatch(r"0x[0-9a-f]+|\d{8,10}", hostname))


def split_domain(hostname: str) -> tuple[int, str]:
    """Return (number of subdomains, registered domain).

    >>> split_domain("login.mail.example.co.in")
    (2, 'example.co.in')
    """
    if is_ip_address(hostname):
        return 0, hostname
    labels = [label for label in hostname.split(".") if label]
    suffix_parts = 1
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL:
        suffix_parts = 2
    size = suffix_parts + 1
    return max(0, len(labels) - size), ".".join(labels[-size:])


def validate_for_scanning(url: object) -> ParsedURL:
    """Stricter check for user input: the hostname must look like a real one."""
    parsed = parse_url(url)
    host = parsed.hostname
    if is_ip_address(host):
        return parsed
    if "." not in host.strip("."):
        raise InvalidURLError(f"'{host}' is not a full website name, e.g. example.com.")
    if not _HOSTNAME.match(host):
        raise InvalidURLError("The website name contains characters that are not allowed.")
    return parsed


def shannon_entropy(text: str) -> float:
    """Average information per character, in bits. Random-looking text is higher."""
    if not text:
        return 0.0
    total = len(text)
    return -sum(n / total * math.log2(n / total) for n in Counter(text).values())


def matched_patterns(url: str) -> list[str]:
    """Names of the suspicious patterns found in ``url`` (used by the app)."""
    text = parse_url(url).normalised
    return [name for name, pattern in SUSPICIOUS_PATTERNS.items() if pattern.search(text)]


def extract_features(url: object) -> dict[str, float]:
    """Return all features of one URL as ``{feature name: number}``.

    Raises:
        InvalidURLError: if the value is missing, empty, or not a web URL.
    """
    parsed = parse_url(url)
    text, host = parsed.normalised, parsed.hostname
    lowered = text.lower()
    digits = sum(ch.isdigit() for ch in text)
    is_ip = is_ip_address(host)
    subdomains, registered_domain = split_domain(host)
    letters_only = [] if is_ip else host

    features = {
        "url_length": len(text),
        "hostname_length": len(host),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "path_depth": sum(1 for part in parsed.path.split("/") if part),
        "num_dots": text.count("."),
        "num_hyphens": text.count("-"),
        "num_underscores": text.count("_"),
        "num_slashes": text.count("/"),
        "num_question_marks": text.count("?"),
        "num_equal_signs": text.count("="),
        "num_ampersands": text.count("&"),
        "num_digits": digits,
        "digit_ratio": digits / len(text) if text else 0.0,
        "num_special_chars": sum(not ch.isalnum() and ch not in "./-_?=&:@" for ch in text),
        "has_ip_address": is_ip,
        "has_https": parsed.scheme == "https",
        "num_subdomains": subdomains,
        "hostname_hyphens": host.count("-"),
        "hostname_digits": sum(ch.isdigit() for ch in letters_only),
        "hostname_entropy": shannon_entropy(host),
        "has_long_hostname": len(host) > LONG_HOSTNAME_LENGTH,
        "has_punycode": "xn--" in host,
        "has_suspicious_tld": not is_ip and host.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS,
        "is_shortened": registered_domain in SHORTENER_DOMAINS,
        "has_suspicious_pattern": any(p.search(text) for p in SUSPICIOUS_PATTERNS.values()),
        "has_at_symbol": parsed.has_userinfo or "@" in text,
        "has_suspicious_port": parsed.bad_port,
        "has_url_encoding": bool(_PERCENT_ENCODING.search(text)),
        "has_hex_string": bool(_HEX_STRING.search(text)),
        "num_suspicious_words": sum(lowered.count(word) for word in SUSPICIOUS_WORDS),
        "suspicious_word_in_host": any(word in host for word in SUSPICIOUS_WORDS),
    }
    return {name: float(features[name]) for name in FEATURE_NAMES}


def extract_feature_frame(urls: Iterable[str]) -> pd.DataFrame:
    """Extract features for many valid URLs: one row per URL."""
    return pd.DataFrame([extract_features(url) for url in urls], columns=FEATURE_NAMES)


if __name__ == "__main__":  # python -m src.feature_extraction "example.com/login"
    import sys

    example = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.0.1/login?verify=1"
    try:
        for feature, value in extract_features(example).items():
            print(f"{feature:<26}{value:g}")
    except InvalidURLError as error:
        sys.exit(f"Invalid URL: {error}")
