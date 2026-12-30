"""Pronounce common numeric expressions in English speech."""

from datetime import date
from ipaddress import AddressValueError, IPv4Address
import re


_ENGLISH_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)
_MONTHS = {name.lower(): month for month, name in enumerate(_ENGLISH_MONTH_NAMES, 1)}
_MONTH = "|".join(_ENGLISH_MONTH_NAMES)
_DAY = r"(?P<day>0?[1-9]|[12][0-9]|3[01])(?P<ordinal>st|nd|rd|th)?"
_YEAR = r"(?P<year>[1-9][0-9]{3})(?![\w:/-]|[.,][0-9])"
_MONTH_FIRST = re.compile(
    rf"(?<![\w/.-])(?P<month>{_MONTH})[ \t]+{_DAY},[ \t]+{_YEAR}", re.IGNORECASE,
)
_DAY_FIRST = re.compile(
    rf"(?<![\w/.-]){_DAY}[ \t]+(?P<month>{_MONTH})[ \t]+{_YEAR}", re.IGNORECASE,
)
_DOLLARS = re.compile(
    r"(?:(?<![\w/.$=+−-])(?P<sign>[-−+])?|(?<=[0-9][–—-]))"
    r"\$(?P<dollars>[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2}|[1-9][0-9]{0,8}|0)"
    r"(?:\.(?P<cents>[0-9]{1,2}))?(?:[ \t]*/[ \t]*(?P<period>hour|day|week|month|year))?"
    r"(?![\w/%]|[.,][0-9])", re.IGNORECASE,
)
_LARGE_CARDINAL = re.compile(
    r"(?:(?P<separator>:[ \t]+)|(?<![\w.,/:=$#%+−-]))(?P<sign>[-−+]?)"
    r"(?P<value>[1-9][0-9]{0,2}(?:,[0-9]{3}){1,4}|[1-9][0-9]{2,14})"
    r"(?![\w/:=%−-]|[.,][0-9])"
)
_TRANSCRIPT_INTEGER = re.compile(
    r"(?<![\w.,/:$#])([1-9][0-9]{0,2}(?:,[0-9]{3}){1,4}|0|[1-9][0-9]{0,14})(?![\w/:]|[.,][0-9])"
)
_WRITTEN_PRODUCT = re.compile(r"(?<=[0-9])[ \t]*[xX×][ \t]*(?=[0-9])")
_SPOKEN_PRODUCT = re.compile(r"\b(?:multiplied by|times)\b", re.IGNORECASE)
_IPV4 = re.compile(
    r"(?<![\w.])(?P<address>(?:[0-9]{1,3}\.){3}[0-9]{1,3})"
    r"(?::(?P<port>[0-9]{1,5})|/(?P<prefix>[0-9]{1,2}))?"
    r"(?![\w:]|[./][0-9])"
)
_DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def spell_english_ipv4(text: str) -> str:
    """Speak each dotted address group and preserve an optional port or prefix."""
    def digits(value: str) -> str:
        return " ".join(_DIGITS[int(digit)] for digit in value)

    def address(match: re.Match) -> str:
        literal, port, prefix = match.group("address", "port", "prefix")
        try:
            IPv4Address(literal)
        except AddressValueError:
            return match[0]
        if (port is not None and int(port) > 65535) or (prefix is not None and int(prefix) > 32):
            return match[0]
        spoken = " dot ".join(digits(octet) for octet in literal.split("."))
        if port is not None:
            return f"{spoken} port {digits(port)}"
        if prefix is not None:
            return f"{spoken} slash {digits(prefix)}"
        return spoken

    return _IPV4.sub(address, text)


def normalize_product_transcript(text: str) -> str | None:
    """Compare an uttered product with its written transcription."""
    text = _WRITTEN_PRODUCT.sub(" times ", text)
    if not _SPOKEN_PRODUCT.search(text):
        return None
    from num2words import num2words

    text = _SPOKEN_PRODUCT.sub("times", text)
    return _TRANSCRIPT_INTEGER.sub(
        lambda match: num2words(int(match[0].replace(",", "")), lang="en").replace(",", "").replace(" and ", " "),
        text,
    )


def spell_english_large_cardinals(text: str) -> str:
    """Expand standalone large integers without matching fragments of other notation."""
    if not _LARGE_CARDINAL.search(text):
        return text
    from num2words import num2words

    def cardinal(match: re.Match) -> str:
        value = int(match["value"].replace(",", ""))
        sign = {"-": "minus ", "−": "minus ", "+": "plus ", "": ""}[match["sign"]]
        boundary = ":\n" if match["separator"] else ""
        return boundary + sign + num2words(value, lang="en").replace(",", "").replace(" and ", " ")

    return _LARGE_CARDINAL.sub(cardinal, text)


def spell_english_money_and_dates(text: str) -> str:
    """Expand dollar amounts and valid named dates while retaining their values."""
    if not (_DOLLARS.search(text) or _MONTH_FIRST.search(text) or _DAY_FIRST.search(text)):
        return text
    from num2words import num2words

    def money(match: re.Match) -> str:
        dollars = int(match["dollars"].replace(",", ""))
        cents = int((match["cents"] or "").ljust(2, "0"))
        words = []
        if dollars or not cents:
            amount = num2words(dollars, lang="en").replace(",", "").replace(" and ", " ")
            words.append(f"{amount} {'dollar' if dollars == 1 else 'dollars'}")
        if cents:
            words.append(f"{num2words(cents, lang='en')} {'cent' if cents == 1 else 'cents'}")
        sign = {"-": "minus ", "−": "minus ", "+": "plus ", None: ""}[match["sign"]]
        period = f" per {match['period'].lower()}" if match["period"] else ""
        return sign + " and ".join(words) + period

    def calendar(match: re.Match) -> str:
        year, month, day = int(match["year"]), _MONTHS[match["month"].lower()], int(match["day"])
        try:
            date(year, month, day)
        except ValueError:
            return match.group()
        if match["ordinal"] and not num2words(day, to="ordinal_num", lang="en").endswith(match["ordinal"].lower()):
            return match.group()
        day_words = num2words(day, to="ordinal", lang="en")
        year_words = num2words(year, to="year", lang="en")
        if match.re is _DAY_FIRST:
            return f"{day_words} of {match['month']} {year_words}"
        return f"{match['month']} {day_words}, {year_words}"

    return _DAY_FIRST.sub(calendar, _MONTH_FIRST.sub(calendar, _DOLLARS.sub(money, text)))
