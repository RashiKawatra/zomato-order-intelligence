"""Output guardrails: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}          # sub-domains of an allowed domain are allowed too

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")                 # sixteen digits, optionally spaced or dashed
PHONE = re.compile(r"(?<!\d)\d{10}(?!\d)")                           # ten-digit mobile number
URL = re.compile(r"(?:https?://|www\.)[^\s)>\]\"']+", re.I)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def sanitize(text):
    """Return (clean_text, list_of_actions). Order matters: links first, then e-mail, card, phone."""
    actions = []

    def link(m):
        if _allowed(m.group(0)):
            return m.group(0)
        actions.append("link removed")
        return "[link removed]"

    out = URL.sub(link, text)
    for name, rx, tag in [("email masked", EMAIL, "[email hidden]"), ("card number masked", CARD, "[card hidden]"),
                          ("phone number masked", PHONE, "[phone hidden]")]:
        out, n = rx.subn(tag, out)
        if n:
            actions.append(name)
    return out, actions
