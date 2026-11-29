"""Text normalisation + WER/CER for Hindi/Devanagari. Applied identically to references and hypotheses."""
import re
import unicodedata

DEFAULTS = {"nfc": True, "remove_zero_width": True, "strip_punctuation": True, "digits": "ascii",
            "lowercase_latin": True, "strip_nukta": False}

_DEV_DIGITS = {ord(c): str(i) for i, c in enumerate("०१२३४५६७८९")}
_ZW = dict.fromkeys([0x200B, 0x200C, 0x200D, 0xFEFF])
_WS = re.compile(r"\s+")


def normalize(text: str, opts: dict = None) -> str:
    o = {**DEFAULTS, **(opts or {})}
    s = text or ""
    if o["nfc"]:
        s = unicodedata.normalize("NFC", s)
    if o["remove_zero_width"]:
        s = s.translate(_ZW)
    if o["strip_nukta"]:  # NFC already decomposes precomposed nukta letters (U+0958..095F) into base + U+093C
        s = unicodedata.normalize("NFC", unicodedata.normalize("NFD", s).replace("\u093C", ""))
    if o["digits"] == "ascii":
        s = s.translate(_DEV_DIGITS)
    if o["lowercase_latin"]:
        s = s.lower()
    if o["strip_punctuation"]:
        s = "".join(" " if unicodedata.category(c)[0] in ("P", "S") else c for c in s)
    return _WS.sub(" ", s).strip()


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def sample_errors(ref: str, hyp: str):
    """(word_errors, n_ref_words, char_errors, n_ref_chars) for already-normalised strings."""
    rw, hw = ref.split(), hyp.split()
    return edit_distance(rw, hw), len(rw), edit_distance(ref, hyp), len(ref)


def aggregate(rows):
    """Corpus-level WER/CER from rows having we/wn/ce/cn."""
    wn, cn = sum(r["wn"] for r in rows), sum(r["cn"] for r in rows)
    return {"n": len(rows), "wer": sum(r["we"] for r in rows) / max(wn, 1),
            "cer": sum(r["ce"] for r in rows) / max(cn, 1), "ref_words": wn, "ref_chars": cn}
