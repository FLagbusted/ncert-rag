"""How much does a citation need the book in it? Counted over the chunks the box serves.

    python scripts/citation_ambiguity.py [tenant]

These are the numbers behind DECISIONS 59 and `books.py`: how many (class, subject,
medium) groups hold more than one book, how many chunks sit in one, and how many
(class, subject, medium, chapter) labels name more than one book -- i.e. how often the
citation a teacher reads on paper could point at two different books.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

groups = defaultdict(set)        # (class, subject, medium) -> book codes
chunks = defaultdict(int)        # same key -> chunk count
labels = defaultdict(set)        # (class, subject, medium, chapter) -> book codes
total = 0
tenant = sys.argv[1] if len(sys.argv) > 1 else "dev"
for f in sorted(Path(f"data/tenants/{tenant}/chunks").rglob("*.chunks.jsonl")):
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        c = json.loads(line)
        k = (c["class"], c["subject"], c["medium"])
        groups[k].add(c["book_code"])
        chunks[k] += 1
        labels[(*k, c.get("chapter"))].add(c["book_code"])
        total += 1

multi = {k for k, v in groups.items() if len(v) > 1}
in_multi = sum(n for k, n in chunks.items() if k in multi)
multi_labels = sum(1 for v in labels.values() if len(v) > 1)
print(f"chunks                                  {total}")
print(f"(class, subject, medium) groups          {len(groups)}")
print(f"  ... holding more than one book         {len(multi)}")
print(f"chunks in such a group                   {in_multi} = {in_multi/total:.1%}")
print(f"(class, subject, medium, chapter) labels {len(labels)}")
print(f"  ... naming more than one book          {multi_labels}")
