"""Separate a citation's delivery URL, explicit record identifier and printed title."""

import re

from . import research_identifiers as identifiers


_LABEL = re.compile(r"(?<![\w/])(?:doi|arxiv|pmid|pmcid|pubmed(?:\s+id)?)(?:\s*[:#]\s*|\s+)", re.I)
_LINK = re.compile(r"https?://\S+", re.I)
_MARKDOWN = re.compile(r"\[([^\[\]]+)\]\((https?://[^\s]+)\)", re.I)
_AVAILABLE = re.compile(
    r"(.+?)\s+available from:\s+(https?://\S+)(?:\s+\(accessed [^()]+\)\.?)?", re.I
)
_PMC = re.compile(r"\[(PMC[0-9]+)\]\.?", re.I)
_IN_WORK = re.compile(r"\b(?:pp?\.?|pages?|folios?)\s+\d+[rv]?\s+(?:of|in|from)\s+", re.I)
_LOCATOR = re.compile(
    r",\s*(?:pp?\.?|pages?|fol(?:io)?\.?|leaves|leaf|ch(?:apter)?\.?)\s+"
    r"(?:[0-9]+[rv]?|[ivxlcdm]+)(?:\s*[-–]\s*(?:[0-9]+[rv]?|[ivxlcdm]+))?\.?$", re.I
)


def printed_title(name, *, collection=False):
    """Page, folio or chapter numbers do not turn a book into a different book."""
    if collection:
        # A collection note can put its page before the work it cites.
        name = _IN_WORK.split(name, maxsplit=1)[-1]
    return _LOCATOR.sub("", name)


def explicit(text, *, collection=False):
    """Recognize a labeled ID in a bibliography. Ambiguous labels cannot add support."""
    labels = list(_LABEL.finditer(text))
    if not labels:
        pmc = _PMC.findall(text)
        if pmc:
            return identifiers.record(pmc[0]) if len(pmc) == 1 else ""
        return identifiers.record(text, collection=collection)
    if len(labels) > 1:
        return ""
    match = labels[0]
    value = text[match.end():].split(maxsplit=1)
    if not value:
        return ""
    if len(value) > 1 and not collection:
        # Only a terminal citation, a category, or separated bibliographic details can
        # supply a record. Do not silently truncate a split number or a title.
        category = re.fullmatch(r"\[[a-zA-Z.-]+\](?:\s+\([0-9]{4}\))?\.?", value[1])
        if not category and not value[0].endswith((",", ";")):
            return ""
    token = value[0].rstrip(".,;")
    # Drop a closing citation bracket only if the suffix itself is unbalanced.
    for left, right in (("(", ")"), ("[", "]")):
        if token.endswith(right) and token.count(right) > token.count(left):
            token = token[:-1]
    return identifiers.record(match[0] + token)


def split_url(name, *, collection=False):
    """Keep the host when a URL is followed by a citation. Never select among multiple URLs."""
    if len(_LINK.findall(name)) == 1:
        link = _MARKDOWN.fullmatch(name) or _AVAILABLE.fullmatch(name)
        if link and "://" not in link[1]:
            return link[2], link[1].strip()
    if collection:
        urls = _LINK.findall(name)
        if len(urls) == 1 and not name.lower().startswith(("https://", "http://")):
            return urls[0].rstrip(".,;"), None
    fields = name.split(maxsplit=1)
    if len(fields) == 1:
        return name, None
    url, rest = fields
    if "://" in rest:
        return name, None
    if len(rest) > 2 and (rest[0], rest[-1]) in {("(", ")"), ("[", "]")}:
        return url, rest[1:-1].strip()
    if _LABEL.match(rest):
        return url, rest
    if collection:
        return url.rstrip(","), None
    return name, None


def references(name):
    """Preserve every explicit reference for exclusion even if the whole note is ambiguous."""
    for label, link in _MARKDOWN.findall(name):
        yield link
    for pmc in _PMC.findall(name):
        yield pmc
    for url in _LINK.findall(name):
        yield url.rstrip(".,;")
    if "://" in name:
        _, annotation = split_url(name, collection=True)
        if annotation:
            yield annotation
    for label in _LABEL.finditer(name):
        # A printed title may be the only common part of a URL annotation
        # and a full bibliographic citation. Ignore generic introductory text.
        prefix = name[:label.start()].rstrip()
        if prefix.endswith(("(", "[")):
            title = prefix[:-1].strip()
            if len(title.split()) >= 3 and "://" not in title:
                yield title
        token = name[label.end():].split(maxsplit=1)
        if token:
            yield label[0] + token[0].rstrip(",;")
