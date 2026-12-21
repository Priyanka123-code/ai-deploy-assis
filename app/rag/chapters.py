"""Which chapter and platform of a big OEM guide a page belongs to, read from the PDF's bookmarks.

A guide with 10,000+ pages explains the same topic once per platform (VMware, Hyper-V, Azure, ...).
The chapter path is a more reliable label than the nearest heading on the page, and the platform lets a
search stay inside one platform. Pages that are not about one platform (planning, deployment, common
features) are tagged "shared" and are always searched together with the chosen platform.
"""
from dataclasses import dataclass

SHARED_PLATFORM = "shared"
WORKLOAD_CHAPTER = "Workloads"  # Veeam guide: the level-1 chapter whose level-2 entries are the platforms
MAX_LEVEL = 3  # chapter > platform or section > subsection is enough for a breadcrumb


@dataclass(frozen=True)
class Segment:
    start: int  # first page (1-based)
    end: int  # last page, inclusive
    chapter: str
    platform: str
    breadcrumb: str

    def payload(self) -> dict:
        return {"chapter": self.chapter, "platform": self.platform, "breadcrumb": self.breadcrumb}


def build_segments(toc: list, page_count: int, workload_chapter: str = WORKLOAD_CHAPTER,
                   max_level: int = MAX_LEVEL) -> list[Segment]:
    """Turn PDF bookmarks ([[level, title, page], ...]) into page ranges that each carry a tag.

    Pages before the first bookmark get no segment (their tag stays unknown). A bookmark that points
    backwards is ignored. When two bookmarks start on the same page, the later (deeper) one wins.
    """
    starts: list[tuple[int, list[str]]] = []
    chain: list[str] = []
    for level, title, page in toc:
        if not 1 <= page <= page_count or (starts and page < starts[-1][0]):
            continue
        level = min(level, len(chain) + 1)  # tolerate bookmarks that skip a level
        del chain[level - 1:]
        chain.append(" ".join(str(title).split()))
        if level > max_level:
            continue
        if starts and page == starts[-1][0]:
            starts[-1] = (page, list(chain))
        else:
            starts.append((page, list(chain)))

    segments = []
    for i, (start, names) in enumerate(starts):
        end = starts[i + 1][0] - 1 if i + 1 < len(starts) else page_count
        in_workloads = names[0] == workload_chapter and len(names) >= 2
        segments.append(Segment(start=start, end=end, chapter=names[0],
                                platform=names[1] if in_workloads else SHARED_PLATFORM,
                                breadcrumb=" > ".join(names[:MAX_LEVEL])))
    return segments


def segment_for_page(segments: list[Segment], page: int) -> Segment | None:
    for segment in segments:
        if segment.start <= page <= segment.end:
            return segment
    return None