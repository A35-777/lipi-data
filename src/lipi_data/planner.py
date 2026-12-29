"""Intent and constraints shared by the row executor and the span verifier."""

from __future__ import annotations
import re, unicodedata
from functools import lru_cache
from dataclasses import dataclass, asdict
from .answer import is_summary_query

ID = re.compile(
    r"(?<![\w-])(?:[a-z]{1,12}(?:[-/]\d+)+(?:-[a-z0-9]+)*|[a-z]{1,6}\d{2,})(?![\w-])",
    re.I | re.ASCII,
)
# Map equivalence classes, not individual documents or values.
ALIASES = {
    "net": "नेट|शुद्ध|নেট|நிகர|నికర|ચોખ્ખી|ನಿವ್ವಳ|അറ്റ",
    "amount": "अमाउंट|अमाउन्ट|रकम|राशि|रक्कम|পরিমাণ|টাকা|தொகை|మొత్తము|రాశి|રકમ|ತೊತ್ತ|ಮೊತ್ತ|തുക|rakam|rashi|thogai|taka|amt",
    "total": "कुल|एकूण|মোট|மொத்த|మొత్తం|કુલ|ಒಟ್ಟು|ആകെ|mot|kul",
    "price": "कीमत|मूल्य|दाम|किंमत|দাম|விலை|ధర|કિંમત|ಬೆಲೆ|വില|keemat|daam|vilai",
    "quantity": "পরিমাণ কতটি|কতটি|मात्रा|संख्या|নগ|அளவு|పరిమాణం|જથ્થો|ಪ್ರಮಾಣ|അളവ്|qty|units",
    "customer": "ग्राहक|কাস্টমার|গ্রাহক|வாடிக்கையாளர்|కస్టమర్|ગ્રાહક|ಗ್ರಾಹಕ|ഉപഭോക്താവ്|grahak|client",
    "date": "तारीख|दिनांक|তারিখ|தேதி|తేదీ|તારીખ|ದಿನಾಂಕ|തീയതി|tarikh",
    "status": "स्थिती|स्थिति|स्टेटस|অবস্থা|நிலை|స్థితి|સ્થિતિ|ಸ್ಥಿತಿ|സ്ഥിതി",
    "closing": "क्लोजिंग|अंतिम|শেষ|இறுதி|ముగింపు|અંતિમ|ಅಂತಿಮ|അവസാന|ending",
    "opening": "ओपनिंग|प्रारंभिक|शुरुआती|প্রথম|தொடக்க|ప్రారంభ|શરૂઆત|ಆರಂಭ|ആരംഭ|initial",
    "invoice": "इनवॉइस|इनवाइस|চালান|விலைப்பட்டியல்|బిల్లు|ઇન્વૉઇસ|ಸರಕುಪಟ್ಟಿ|ഇൻവോയ്സ്",
    "balance": "बकाया|बाकी|বাকি|மீதி|బకాయి|બાકી|ಬಾಕಿ|ബാക്കി|outstanding|baaki",
    "credit": "क्रेडिट|ক্রেডিট|கிரெடிட்|క్రెడిట్|ક્રેડિટ|ಕ್ರೆಡಿಟ್|ക്രെഡിറ്റ്|credits",
    "average": "औसत|सरासरी|গড়|சராசரி|సగటు|સરેરાશ|ಸರಾಸರಿ|ശരാശരി|avg|mean",
    "sum": "जोड़|योग|बेरीज|যোগফল|கூட்டுத்தொகை|మొత్తము కలిపి|સરવાળો|ಮೊತ್ತವನ್ನು ಸೇರಿಸಿ|കൂട്ടുക",
    "grade points": "ग्रेड पॉइंट्स|ग्रेड अंक",
    "graduation": "ग्रेजुएशन",
    "minimum": "न्यूनतम|कम से कम|min|smallest|lowest|least",
    "maximum": "अधिकतम|max|largest|highest|greatest",
    "order": "ऑर्डर|আদেশ",
    "pg": "post graduate|postgraduate",
    "difference": "absolute change|absolute difference|अंतर|फरक|পার্থক্য|வேறுபாடு|తేడా|તફાવત|ವ್ಯತ್ಯಾಸ|വ്യത്യാസം",
    "honors": "honours",
    "stock": "स्टॉक|स्टाक|भंडार|মজুত|இருப்பு|నిల్వ|સ્ટોક|ದಾಸ್ತಾನು|സ്റ്റോക്ക്|inventory",
    "count": "गिनती|गिनो|गणना",
}
ALIASES.update(
    {
        "amount": ALIASES["amount"] + "|ਰਕਮ|رقم|rakkam|raashi|mottam|mottham|thuka",
        "date": ALIASES["date"] + "|ਮਿਤੀ|ਤਾਰੀਖ|تاریخ|tareekh|tarikh|tithi|thethi",
        "days": "दिनों|दिन|दिवस|দিন|நாட்கள்|రోజులు|రోజుల|ದಿನಗಳು|ദിവസം|દિવસ|ਦਿਨ|دن|din|dino",
        "total": ALIASES["total"] + "|ਕੁੱਲ|کل|motham|kulam",
        "average": ALIASES["average"] + "|ਔਸਤ|اوسط|ausat|sarasari",
        "difference": ALIASES["difference"] + "|ਅੰਤਰ|فرق|antar|farak|fark",
        "sum": ALIASES["sum"] + "|ਜੋੜ|مجموعہ|jod|jodo",
        "quantity": ALIASES["quantity"] + "|ਮਾਤਰਾ|مقدار",
    }
)
_REPLACEMENTS = [
    (re.compile(r"(?<![^\W\d_])(?:" + v + r")(?![^\W\d_])", re.I), k)
    for k, v in ALIASES.items()
]


@lru_cache(8192)
def normal(text: str) -> str:
    s = (
        unicodedata.normalize("NFKC", text)
        .casefold()
        .replace("_", " ")
        .replace("–", "-")
        .replace("‑", "-")
    )
    s = s.replace("পরিমাণ কতটি", "quantity")
    for pat, key in _REPLACEMENTS:
        if key == "minimum":
            # Abbreviated elapsed time inside a filter is a literal.
            s = pat.sub(
                lambda m: (
                    m[0]
                    if m[0] == "min" and s[: m.start()].rstrip()[-1:].isdigit()
                    else key
                ),
                s,
            )
        else:
            s = pat.sub(key, s)
    return " ".join(s.split())


def words(text):
    return [
        x[:-1]
        if x.endswith("s") and not x.endswith(("ss", "us", "is", "ies")) and len(x) > 3
        else ("delivery" if x == "deliveries" else x)
        for x in re.findall(r"[a-z0-9]+", text.lower())
    ]


@dataclass(frozen=True)
class Plan:
    query: str
    normalized: str
    entities: tuple[str, ...]
    intent: str
    attribute: str
    answer_type: str
    conditions: tuple[str, ...]
    years: tuple[str, ...]
    negated: bool
    unit: str

    def to_dict(self):
        return asdict(self)


CODE = re.compile(
    r"(?<![\w/-])[A-Za-z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)+(?![\w/-])", re.ASCII
)


def schema(records):
    headers = set()
    keys = set()
    for r in records:
        table = r.get("table")
        if not table:
            continue
        headers.update(
            h
            for h in table["headers"]
            if not h.isdecimal() and ("_" in h or any(c.isdigit() for c in h))
        )
        for row in table["rows"]:
            for v in row:
                if CODE.fullmatch(v) or ID.fullmatch(v):
                    keys.add(v.upper())
    return headers, keys


def plan_query(q: str, headers=(), keys=()) -> Plan:
    raw = "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() else c
        for c in unicodedata.normalize("NFKC", q)
    ).replace("‑", "-")
    masked = raw
    for h in sorted(headers, key=lambda h: (-len(h), h)):
        if h.casefold() in masked.casefold():
            masked = re.sub(
                r"(?<!\w)" + re.escape(h) + r"(?!\w)", " ", masked, flags=re.I
            )
    masked = re.sub(r"\b\w+_\w+\b", " ", masked)
    matches = []
    for m in CODE.finditer(masked):
        code = m[0].upper()
        prefix = re.split("[-/]", code)[0]
        if code in keys or (
            m[0].isupper()
            and (
                any(
                    x.startswith(prefix + "-") or x.startswith(prefix + "/")
                    for x in keys
                )
                or any(c.isdigit() for c in code)
            )
        ):
            matches.append((m.start(), code))
    for m in ID.finditer(masked):
        if not any(i <= m.start() < i + len(v) for i, v in matches):
            matches.append((m.start(), m[0].upper()))
    ids = tuple(dict.fromkeys(v for i, v in sorted(matches)))
    n = normal(raw)
    filters = normal(masked)
    dates_removed = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", filters)
    years = tuple(re.findall(r"(?<![\w-])(?:19|20)\d{2}\b", dates_removed))
    cond = (
        tuple(
            re.split(
                r"\s+and\s+",
                re.split(r"\b(?:where|with filter)\b", n, maxsplit=1)[1].strip(" ?."),
            )
        )
        if re.search(r"\b(?:where|with filter)\b", n) and not re.match(r"^where\b", n)
        else ()
    )
    neg = bool(
        re.search(r"\b(?:excluding|except|not|without|exclude)\b|नहीं|ছাড়া|தவிர", n)
    )
    unit = re.search(
        r"₹|\$|£|€|\b(?:usd|inr|eur|gbp|kg|km|hours?|days?|litres?)\b|%", filters
    )
    attr_src = filters
    for eid in ids:
        attr_src = re.sub(r"(?<!\w)" + re.escape(eid) + r"(?!\w)", " ", attr_src, flags=re.I)
    attr = next(
        (
            a
            for a in (
                "net amount",
                "invoice total",
                "closing stock",
                "opening stock",
                "grade points",
                "cpi",
                "spi",
                "credit",
                "balance",
                "quantity",
                "price",
                "amount",
                "customer",
                "status",
                "mode",
                "date",
                "version",
                "order",
                "invoice",
            )
            if re.search(r"\b" + a + r"\b", attr_src)
        ),
        "",
    )
    typ = (
        "money"
        if attr in ("amount", "price", "invoice total", "net amount", "balance")
        else "number"
        if attr
        in (
            "cpi",
            "spi",
            "credit",
            "quantity",
            "grade points",
            "closing stock",
            "opening stock",
        )
        else attr or "passage"
    )
    record = bool(
        re.search(
            r"\b(?:rows?|records?|orders?|invoices?|deliveries|receipts?|entries|transactions?|vouchers?|employees?|customers?|products?|shipments?|items?|students?|tickets?|samples?)\b",
            n,
        )
    )
    op = "lookup" if ids or attr else "extract"
    if is_summary_query(q):
        op = "summary"
    elif re.search(
        r"\b(?:standard deviation|median|variance|forecast|predict|percentile)\b", n
    ):
        op = "unsupported"
    elif attr in ("cpi", "spi", "credit", "grade points") or re.search(
        r"\baudit(?:ing)?\s+course", n
    ):
        op = "requirement"
    elif (
        len(years) == 2
        and re.search(r"\b(?:change|changed|difference|gap|compare)\b", n)
        and not re.search("percent|growth", n)
    ):
        op = "difference"
    elif re.search(r"\b(?:days between|days apart|elapsed days)\b", n):
        op = "days"
        attr = "date"
    elif re.search(
        r"\b(?:percent(?:age)? (?:change|increase|growth|decrease)|growth rate)\b", n
    ):
        op = "change"
    elif re.search(r"\b(?:percentage|percent|what share)\b", n):
        op = "percent"
    elif re.search(r"\bratio\b", n):
        op = "ratio"
    elif re.search(
        r"\b(?:difference|how much (?:more|higher|lower)|gap (?:in|between)|minus|compare)\b",
        n,
    ):
        op = "difference"
    elif re.search(r"\b(?:top|bottom)\s+\d+|\brank\b", n):
        op = "rank"
    elif re.search(r"\bcount\b|\bnumber of\b", n) or (
        record
        and not ids
        and attr
        not in (
            "quantity",
            "amount",
            "net amount",
            "price",
            "closing stock",
            "opening stock",
        )
        and re.search(r"\bhow many\b|\bkitn[ei]\b|कितने|কত|எத்தனை|ఎన్ని|ಎಷ್ಟು|എത്ര|કેટલા", n)
    ):
        op = "count"
    elif re.search(r"\baverage\b", n):
        op = "average"
    elif re.search(r"\b(?:minimum|maximum)\b", n) and not re.search(
        r"\b(?:required|eligib|requirement|threshold)", n
    ):
        op = "minimum" if "minimum" in n else "maximum"
    elif (
        (not ids and re.search(r"\b(?:sum|total of|aggregate|combined|add up)\b", n))
        or re.search(r"\bsum\b", n)
        or (
            "total" in n
            and not ids
            and re.search(
                r"\b(?:expenses|sales|all|amounts|orders|ledger|register|revenue|payments|costs|per|by|where|across)\b",
                n,
            )
        )
    ):
        op = "sum"
    if not ids and "total" in words(n) and op == "extract":
        op = "sum"
    if len(years) == 2 and op == "percent":
        op = "change"
    if len(ids) == 2 and "days" in filters and op in {"lookup", "difference", "count"}:
        op = "days"
        attr = "date"
    if op == "days":
        typ = "date"
    return Plan(
        q, n, ids, op, attr, typ, cond, years, neg, unit.group() if unit else ""
    )
