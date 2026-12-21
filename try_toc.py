"""Show how a PDF's table of contents is organised, and which chapters contain given pages.
    python try_toc.py "knowledge_base\\veam\\manuals\\veeam_backup_13_user_guide.pdf" 1982 6300 3485
Reads only the PDF's bookmarks (fast), changes nothing."""
import sys
from collections import Counter

import pymupdf

if len(sys.argv) < 2:
    sys.exit('usage: python try_toc.py "<pdf path>" [page ...]')

doc = pymupdf.open(sys.argv[1])
toc = doc.get_toc(simple=True)  # [[level, title, page], ...]
print(f"{doc.page_count} pages, {len(toc)} bookmarks")
print("bookmarks per level:", dict(sorted(Counter(level for level, _, _ in toc).items())))
print("\nTop-level bookmarks (level 1):")
for level, title, page in toc:
    if level == 1:
        print(f"  p.{page:<6} {title}")

for arg in sys.argv[2:]:
    number = int(arg)
    chain: dict[int, tuple[str, int]] = {}
    for level, title, page in toc:
        if page <= number:
            chain[level] = (title, page)
            for deeper in [k for k in chain if k > level]:
                del chain[deeper]  # a new heading closes the deeper ones before it
    print(f"\nPage {number} sits under:")
    for level in sorted(chain):
        print(f"  {'  ' * (level - 1)}L{level} {chain[level][0]} (starts p.{chain[level][1]})")