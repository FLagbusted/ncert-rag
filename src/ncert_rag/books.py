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
   its title -- a chapter's own name recurs only within that chapter. Drafted by rule,
   then read line by line and corrected; 52 books are deliberately absent because the
   rule found only a recurring section heading ("Exercises", "अध्याय") or because the
   extracted spelling is mangled and the printed page would be needed to settle it.
2. The catalogue entry in the PDF's own `/Title`, which on 38 books is an InDesign source
   path carrying NCERT's book number and name ("11086 - Physics Part I"). Used to settle
   books whose running head was too sparse to vote on, and to cross-check the rest.
   It is romanised for the Hindi books, so the Devanagari running head is preferred where
   both exist.

A class or grade suffix the citation already states is stripped, and titles the book
prints in full capitals are set in title case. To add a book, read its running head or
its printed cover -- do not guess from the subject, which is the thing this table exists
to disambiguate.
"""
from __future__ import annotations

BOOK_TITLES: dict[str, str] = {
    "iemh1": "Ganita Manjari Part I",
    "iemh2": "Ganita Manjari Part II",
    "iesc1": "Exploration",
    "ihga1": "गंगा",
    "ihmh1": "गणित मंजरी",
    "ihsh1": "शारदा",
    "jefp1": "Footprints without Feet",
    "jemh1": "Mathematics",
    "jesc1": "Science",
    "jess1": "Contemporary India – II",
    "jewe2": "Words and Expressions",
    "jhkr1": "कृतिका",
    "jhks1": "क्षितिज",
    "jhsc1": "विज्ञान",
    "jhsp1": "स्पर्श",
    "jhss1": "समकालीन भारत",
    "jhss2": "आर्थिक विकास की समझ",
    "jhva1": "व्याकरणवीथि",
    "jsab1": "अभ्यासवान् भव",
    "keac1": "Accountancy",
    "keac2": "Accountancy",
    "kebo1": "Biology",
    "kebs1": "Business Studies",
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
    "khan1": "अंतराल",
    "khar1": "आरोह",
    "khat1": "अंतरा",
    "khec1": "भारतीय अर्थव्यवस्था का विकास",
    "khgy2": "भौतिक भूगोल के मूल सिद्धांत",
    "khgy3": "भूगोल में प्रयोगात्मक कार्य",
    "khhe1": "मानव पारिस्थितिकी और परिवार विज्ञान — भाग 1",
    "khhe2": "मानव पारिस्थितिकी और परिवार विज्ञान — भाग 2",
    "khmh1": "गणित",
    "khph1": "भौतिकी",
    "khps1": "राजनीतिक सिद्धांत",
    "khps2": "भारत का संविधान — सिद्धांत और व्यवहार",
    "khst1": "अर्थशास्त्र में सांख्यिकी",
    "leac1": "Accountancy – Partnership Accounts",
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
    "lhan1": "अंतराल",
    "lhar1": "आरोह",
    "lhat1": "अंतरा",
    "lhbo1": "जीव विज्ञान",
    "lhch1": "रसायन विज्ञान",
    "lhch2": "रसायन विज्ञान",
    "lhgy2": "भारत ः लोग और अर्थव्यवस्था",
    "lhhs1": "भारतीय इतिहास के कुछ विषय",
    "lhmh1": "गणित",
    "lhmh2": "गणित",
    "lhph1": "भौतिकी",
    "lhph2": "भौतिकी",
    "lhps1": "समकालीन विश्व राजनीति",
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
