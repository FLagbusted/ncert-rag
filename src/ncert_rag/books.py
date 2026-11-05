"""Book titles, by book code.

A citation has to say which book it came from. `class`, `subject` and `medium` do not:
52 of the 81 (class, subject, medium) groups in this corpus hold more than one book, and
254 (class, subject, medium, chapter) labels name more than one book -- two different
Class 12 Politics books both have a chapter 4 -- so a citation built from those fields
alone cannot be followed back to a page. The book CODE always can, and is what the PDFs
are filed under on the box, so `citation_label` carries it for every book. A title is the
readable half, and is never load-bearing: a book missing from this table still cites
unambiguously by its code.

Where these came from, in order of authority:

1. The running head. NCERT prints the book's name at the edge of one side of each spread,
   so a string that recurs as the first or last line across most of a book's CHAPTERS is
   its title -- a chapter's own name recurs only within that chapter. Drafted by
   `scripts/book_titles.py`, then read line by line and corrected.
2. The printed page, read by eye where the draft was mangled or thin. This is where most
   of the Hindi and Sanskrit books came from, and it is the only route left for the 16
   still missing. The first pass at this table stopped at 102 books because the vote ran
   on the raw text layer, and more than half the Hindi books set their running foot in
   Walkman-Chanakya: the foot reads `ekuo Hkwxksy osQ ewy fl¼kar`, so the vote saw nothing
   but `Reprint 2026-27` and called the book untitled. Decoding the font first (the script
   does) drafts them, but the draft still carries the corpus's glyph damage -- `अन्‍ववेषण`
   for अन्वेषण, `कछ` for कुछ -- which only the printed page settles.
3. The catalogue entry in the PDF's own `/Title`, which on 38 books is an InDesign source
   path carrying NCERT's book number and name ("11086 - Physics Part I"). Used to settle
   books whose running head was too sparse to vote on, and to cross-check the rest.
   It is romanised for the Hindi books, so the Devanagari running head is preferred where
   both exist.

The 16 without a title here print none in either margin -- a new-format book carries only
`Grade 9 - Part 1` and its chapter name, and an older one carries the chapter name alone.
They cite by code, which is unambiguous; the cover would settle them, and the corpus holds
chapters only.

A class or grade suffix the citation already states is stripped (`अन्वेषण | कक्षा 9`
becomes `अन्वेषण`) and titles the book prints in full capitals are set in title case; a
part number is kept, because it is often the only thing between two codes. Two books may
share a title -- `keac1` and `keac2` are both `Accountancy` -- and that is fine, since the
code beside it is what a reader follows. To add a book, read its running head or its
printed cover; do not guess from the subject, which is the thing this table exists to
disambiguate, nor from a sibling volume's part number, which the page may not print.
"""
from __future__ import annotations

BOOK_TITLES: dict[str, str] = {
    "iemh1": "Ganita Manjari Part I",
    "iemh2": "Ganita Manjari Part II",
    "iesc1": "Exploration",
    "iest1": "Understanding Society: India and Beyond Part 1",
    "iest2": "Understanding Society: India and Beyond Part 2",
    "ihga1": "गंगा",
    "ihmh1": "गणित मंजरी",
    "ihsc1": "अन्वेषण",
    "ihsh1": "शारदा",
    "isanskritr21": "ऋषिकुल्या",
    "jefp1": "Footprints without Feet",
    "jemh1": "Mathematics",
    "jesc1": "Science",
    "jess1": "Contemporary India – II",
    "jess2": "Understanding Economic Development",
    "jewe2": "Words and Expressions",
    "jhkr1": "कृतिका",
    "jhks1": "क्षितिज",
    "jhmh1": "गणित",
    "jhsc1": "विज्ञान",
    "jhsk1": "शेमुषी – द्वितीयो भागः",
    "jhsp1": "स्पर्श",
    "jhss1": "समकालीन भारत",
    "jhss2": "आर्थिक विकास की समझ",
    "jhsy1": "संचयन",
    "jhva1": "व्याकरणवीथि",
    "jsab1": "अभ्यासवान् भव",
    "keac1": "Accountancy",
    "keac2": "Accountancy",
    "kebo1": "Biology",
    "kebs1": "Business Studies",
    "kebt1": "Biotechnology",
    "kech1": "Chemistry",
    "kecs1": "Computer Science",
    "keec1": "Indian Economic Development",
    "kegy1": "India: Physical Environment",
    "kegy2": "Fundamentals of Physical Geography",
    "kegy3": "Practical Work in Geography",
    "kehb1": "Hornbill",
    "kehe1": "Human Ecology and Family Sciences – Part I",
    "kehe2": "Human Ecology and Family Sciences – Part II",
    "kehs1": "Themes in World History",
    "keip1": "Informatics Practices",
    "kemh1": "Mathematics",
    "keph1": "Physics",
    "keph2": "Physics",
    "keps1": "Political Theory",
    "keps2": "Indian Constitution at Work",
    "kepy1": "Psychology",
    "kesp1": "Snapshots",
    "kest1": "Statistics for Economics",
    "kesy1": "Introducing Sociology",
    "kesy2": "Understanding Society",
    "keww1": "Woven Words",
    "khac1": "लेखाशास्त्र – वित्तीय लेखांकन",
    "khac2": "लेखाशास्त्र – वित्तीय लेखांकन",
    "khan1": "अंतराल",
    "khar1": "आरोह",
    "khat1": "अंतरा",
    "khbo1": "जीव विज्ञान",
    "khbs1": "व्यवसाय अध्ययन",
    "khch1": "रसायन विज्ञान",
    "khch2": "रसायन विज्ञान",
    "khec1": "भारतीय अर्थव्यवस्था का विकास",
    "khgy1": "भारत : भौतिक पर्यावरण",
    "khgy2": "भौतिक भूगोल के मूल सिद्धांत",
    "khgy3": "भूगोल में प्रयोगात्मक कार्य",
    "khhe1": "मानव पारिस्थितिकी और परिवार विज्ञान — भाग 1",
    "khhe2": "मानव पारिस्थितिकी और परिवार विज्ञान — भाग 2",
    "khhs1": "विश्व इतिहास के कुछ विषय",
    "khmh1": "गणित",
    "khph1": "भौतिकी",
    "khph2": "भौतिकी",
    "khps1": "राजनीतिक सिद्धांत",
    "khps2": "भारत का संविधान — सिद्धांत और व्यवहार",
    "khpy1": "मनोविज्ञान",
    "khsk1": "भास्वती",
    "khsk2": "शाश्वती",
    "khst1": "अर्थशास्त्र में सांख्यिकी",
    "khsy1": "समाजशास्त्र परिचय",
    "khsy2": "समाज का बोध",
    "khvt1": "वितान",
    "leac1": "Accountancy – Partnership Accounts",
    "leac2": "Accountancy : Company Accounts and Analysis of Financial Statements",
    "lebo1": "Biology",
    "lebs1": "Business Studies",
    "lebs2": "Business Studies",
    "lebt1": "Biotechnology",
    "leca1": "Computerised Accounting System",
    "lech1": "Chemistry",
    "lech2": "Chemistry",
    "lecs1": "Computer Science",
    "leec2": "Introductory Microeconomics",
    "lefl1": "Flamingo",
    "legy1": "Fundamentals of Human Geography",
    "legy2": "India: People and Economy",
    "lehs1": "Themes in Indian History",
    "lehs2": "Themes in Indian History – Part II",
    "lehs3": "Themes in Indian History – Part III",
    "leip1": "Informatics Practices",
    "lekl1": "Kaleidoscope",
    "lemh1": "Mathematics",
    "lemh2": "Mathematics",
    "leph1": "Physics",
    "leph2": "Physics",
    "leps1": "Contemporary World Politics",
    "leps2": "Politics in India since Independence",
    "lepy1": "Psychology",
    "lesy1": "Indian Society",
    "lesy2": "Social Change and Development in India",
    "levt1": "Vistas",
    "lhac1": "लेखाशास्त्र – साझेदारी खाते",
    "lhac2": "लेखाशास्त्र – कंपनी खाते एवं वित्तीय विवरणों का विश्लेषण",
    "lhan1": "अंतराल",
    "lhar1": "आरोह",
    "lhat1": "अंतरा",
    "lhbo1": "जीव विज्ञान",
    "lhbs1": "व्यवसाय अध्ययन",
    "lhbs2": "व्यवसाय अध्ययन",
    "lhch1": "रसायन विज्ञान",
    "lhch2": "रसायन विज्ञान",
    "lhgy1": "मानव भूगोल के मूल सिद्धांत",
    "lhgy2": "भारत ः लोग और अर्थव्यवस्था",
    "lhhs1": "भारतीय इतिहास के कुछ विषय",
    "lhhs2": "भारतीय इतिहास के कुछ विषय",
    "lhhs3": "भारतीय इतिहास के कुछ विषय",
    "lhmh1": "गणित",
    "lhmh2": "गणित",
    "lhph1": "भौतिकी",
    "lhph2": "भौतिकी",
    "lhps1": "समकालीन विश्व राजनीति",
    "lhps2": "स्वतंत्र भारत में राजनीति",
    "lhpy1": "मनोविज्ञान",
    "lhsk1": "भास्वती",
    "lhsk2": "शाश्वती",
    "lhsy1": "भारतीय समाज",
    "lhsy2": "भारत में सामाजिक परिवर्तन एवं विकास",
    "lhvt1": "वितान",
}


def _letters(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalpha())


def book_title(code: str | None, subject: str | None = None) -> str:
    """The book's printed name, or "" when this corpus has not settled one for it.

    A title that only restates the subject is dropped, because "Class 10 Science —
    Science" tells a teacher nothing the line already said. The test is on letters alone,
    so `business-studies` matches *Business Studies*; a one-word title also matches a
    subject it merely abbreviates, which is `maths` against *Mathematics*. A title of
    several words is never folded away this manner -- *Politics in India since
    Independence* shares a prefix with `political-science` and is the whole point of the
    table -- and neither is a title in another script, since the Devanagari name of a
    Hindi-medium book is exactly what its reader needs.
    """
    title = BOOK_TITLES.get(code or "", "")
    if not title or not subject:
        return title
    a, b = _letters(title), _letters(subject)
    if not a or not b:
        return title
    if a == b:
        return ""
    if " " not in title.strip():
        n = min(len(a), len(b), 4)
        if n == 4 and a[:4] == b[:4]:
            return ""
    return title
