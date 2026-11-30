"""Kruti Dev (legacy, non-Unicode Devanagari font) -> Unicode Hindi.

Many NCERT Hindi books (e.g. class 10 Kshitij, Sparsh) are typeset in a Kruti Dev variant,
so their PDF text layer is ASCII soup: "Hkk"kk dks dksbZ x<+rk ugha]" = "भाषा को कोई गढ़ता नहीं,".
This is a font re-encoding (same text, different code points), not a translation.

NCERT's variant differs from standard Kruti Dev 010: क and फ are drawn as व/प plus a
"Q" stroke ("osQ" = के, "fiQj" = फिर), "”" = ज़्, "è" = ध्, "µ" = —, "\\" = ?, "@" = /.
The mapping was built from the glyphs actually used in the class 10 Hindi books.
"""
from __future__ import annotations

import re

_F, _REPH, _F_ANU, _REPH_F, _PHA = "", "", "", "", "\x01"

# Half forms (consonant + virama). "<half>k" is the full consonant, generated below.
_HALF = {
    "D": "क्", "[": "ख्", "X": "ग्", "?": "घ्", "P": "च्", "T": "ज्", "¥": "ञ्", ".": "ण्",
    "R": "त्", "F": "थ्", "è": "ध्", "U": "न्", "I": "प्", "Ý": "फ्", "C": "ब्",
    "H": "भ्", "E": "म्", "Y": "ल्", "O": "व्", "'": "श्", '"': "ष्", "L": "स्",
    "{": "क्ष्", "”": "ज़्", "Ù": "त्त्", "=": "त्र्", "Ü": "श्र्",
}
_MAP = {
    # independent vowels
    "v": "अ", "vk": "आ", "vkW": "ऑ", "vks": "ओ", "vkS": "औ", "b": "इ", "bZ": "ई", "b±": "ईं",
    "m": "उ", "Å": "ऊ", "Í": "ऋ", "½": "ऋ", ",": "ए", ",s": "ऐ",
    # full consonants and ligatures
    "d": "क", "x": "ग", "p": "च", "N": "छ", "t": "ज", ">": "झ", "V": "ट", "B": "ठ", "M": "ड",
    "<": "ढ", "/": "ध", "r": "त", "n": "द", "u": "न", "i": "प", "Q": "फ", _PHA: "फ", "c": "ब", "e": "म",
    ";": "य", "j": "र", "y": "ल", "o": "व", "l": "स", "g": "ह", "K": "ज्ञ", "J": "श्र",
    "Ø": "क्र", "Ñ": "कृ", "ç": "प्र", "æ": "द्र", "#": "रु", ":": "रू",
    "|": "द्य", "}": "द्व", "í": "द्द", "¼": "द्ध", "Á": "द्म", "â": "हृ", "ã": "ह्म",
    "É": "ह्न", "à": "ह्व", "á": "ह्य", "ß": "ह्र",
    # ङ and the two ligatures that follow it. Ä is the letter itself — "(Ä)" is the
    # fifth label of an exercise list, (ङ), and "vÕ;Ä~xkj" is अय्यङ्गार, so the virama
    # belongs to the glyph after it: "vÄï" = अङ्क, "lÄõhra" = सङ्गीतं.
    "Ä": "ङ", "ï": "्क", "õ": "्ग", "Õ": "य्",
    # Abbreviation sign, two codes for one glyph: "izú iqú ,ú oú" = प्र॰ पु॰ ए॰ व॰
    # (प्रथम पुरुष एकवचन), "bZñiwñ" = ई॰पू॰, "#ñ" = रु॰.
    "ú": "॰", "ñ": "॰",
    # vowel signs and modifiers
    "k": "ा", "f": _F, "h": "ी", "q": "ु", "w": "ू", "å": "ू", "`": "ृ", "s": "े", "S": "ै",
    "ks": "ो", "kS": "ौ", "kas": "ों", "kaS": "ौं", "kW": "ॉ", "W": "ॅ", "a": "ं", "¡": "ँ", "%": "ः", "~": "्", "+": "़",
    "z": "्र", "ª": "्र", "Z": _REPH, "±": "ं" + _REPH, "¯": _F_ANU, "£": _REPH_F,
    # punctuation
    "A": "।", "AA": "॥", "]": ",", "-": ".", "&": "-", "\\": "?", "@": "/", "µ": "—",
    "*": "’", "¶": "“", "¸": "”",
}
_MAP.update(_HALF)
_MAP.update({h + "k": full[:-1] for h, full in _HALF.items()})  # "Fk" = थ, "'k" = श
_DROP = set("$\x9füÔ")
_KEYS = sorted(_MAP, key=len, reverse=True)
_MAXLEN = len(_KEYS[0])

_C = "[\u0915-\u0939\u0958-\u095f]\u093c?"  # one consonant (+ nukta)
_CLUSTER = f"(?:{_C}्)*{_C}"             # half consonants + full consonant
_SIGNS = "[ािीुूृॅॉेैोौंँः]*"
_MODS = "[sSqw`z~a¡+W]*"                 # signs Kruti types between व/प and the "Q" stroke

# Lines that are English even in a Hindi book (NCERT footers, InDesign slugs)
_KEEP_LINE = re.compile(r"Reprint \d{4}-\d{2}|\.indd|\d{1,2}-[A-Z][a-z]{2}-\d{2}")
_KRUTI_WORDS = {"gS", "gSa", "dk", "dh", "ds", "osQ", "dks", "esa", "ls", "vkSj", "fd",
                "Fkk", "Fks", "Fkh", "Hkh", "ij", "ugha", ";g", "og", "rks", "Hkh"}


def looks_like_krutidev(text: str) -> bool:
    words = text.split()
    if len(words) < 8:
        return False
    return sum(w.strip("]A\\-") in _KRUTI_WORDS for w in words) / len(words) > 0.04


def _pre(s: str) -> str:
    s = s.replace("jQ", "#")                           # रु in Walkman-Chanakya: fujQDra = निरुक्तं
    s = s.replace("^^", "‘‘")                          # opening double quote, not ट्ट
    s = re.sub(r"I\+kQ", _PHA + "+", s)               # फ़
    s = re.sub(r"IkQ", _PHA, s)                        # फ
    s = re.sub(rf"o({_MODS})Q", r"d\1", s)             # osQ = के, oqQN = कुछ
    s = re.sub(rf"i({_MODS})Q", _PHA + r"\1", s)       # fiQj = फिर
    # × between letters is ञ् ("i×pe" = पञ्चम); standing alone it is the
    # multiplication sign the physics and maths books print, and must stay one.
    s = re.sub(r"(?<=[A-Za-z])×(?=[A-Za-z])", "¥", s)
    s = s.replace("mQ", "Å")                           # ऊ
    s = re.sub(r"(?<=\S)\^(?=\S)", "", s)        # inside a word ^ = ट्ट, else ‘
    s = re.sub(r"(?<=\S)_(?=[^\s\])])", "", s)   # inside a word _ = ट्ठ, else ;
    return s.replace("^", "‘").replace("_", "")


_LATIN_TOKEN = re.compile(r"^[IVX]+$|^=$")  # Roman section numbers, equals sign


def _convert_word(word: str) -> str:
    return word if _LATIN_TOKEN.match(word) else _convert(word)


def _convert_line(line: str) -> str:
    return " ".join(_convert_word(w) for w in line.split(" "))


def _convert(line: str) -> str:
    s, out, i = _pre(line), [], 0
    while i < len(s):
        for n in range(min(_MAXLEN, len(s) - i), 0, -1):
            piece = s[i:i + n]
            if piece in _MAP:
                out.append(_MAP[piece])
                i += n
                break
        else:
            ch = s[i]
            out.append({"": "ट्ट", "": "ट्ठ", "": ";"}.get(ch, "" if ch in _DROP else ch))
            i += 1
    u = "".join(out)
    # reorder: Kruti types ि before its cluster and र् (reph) after cluster + signs
    u = re.sub(f"{_F}({_CLUSTER})", r"\1ि", u)
    u = re.sub(f"{_F_ANU}({_CLUSTER})", r"\1िं", u)
    u = re.sub(f"{_REPH_F}({_CLUSTER})", r"र्\1ि", u)
    u = re.sub(f"({_CLUSTER}{_SIGNS}){_REPH}", r"र्\1", u)
    u = re.sub("़्", "़्", u)                 # nukta belongs to the consonant
    u = re.sub("([ँं])़", r"़\1", u)
    u = re.sub("([ँं])([ािीुूृेैोौ])", r"\2\1", u)  # bindu goes after the vowel sign
    u = re.sub("्ा", "", u)
    # rare alternative typings: अ+ा, ा+े, doubled signs
    u = u.replace("अा", "आ").replace("ाे", "ो").replace("ाै", "ौ")
    u = re.sub("([ेैुू])\\1", r"\1", u)                    # stray half form + stem = full consonant
    return u.replace(_F, "").replace(_REPH, "").replace(_F_ANU, "").replace(_REPH_F, "")


def krutidev_to_unicode(text: str) -> str:
    return "\n".join(l if _KEEP_LINE.search(l) else _convert_line(l)
                     for l in text.split("\n"))
