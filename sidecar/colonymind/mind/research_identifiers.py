"""Offline identity for stable research records, independent of delivery format.

Return None outside the supported namespaces, or an empty key for an
unusable reference within them. A key never verifies the underlying report.
"""
from __future__ import annotations

import re
from urllib.parse import unquote

_DOI_HOSTS = {"doi.org", "dx.doi.org"}
_PREPRINT_HOSTS = {"arxiv.org", "export.arxiv.org", "ar5iv.labs.arxiv.org", "ar5iv.org"}
_PAPER = re.compile(r"([0-9]{2})(0[1-9]|1[0-2])\.([0-9]{4,5})(?:v[1-9][0-9]*)?")
_LEGACY = re.compile(r"([a-z][a-z-]*(?:\.[a-z]{2})?)/([0-9]{2})(0[1-9]|1[0-2])([0-9]{3})(?:v[1-9][0-9]*)?")
_DOI = re.compile(r"10\.[0-9]{4,9}/[-._;()/:a-z0-9+]+")
_LABEL = re.compile(r"(doi|arxiv|pmid|pmcid|pubmed(?:\s+id)?)(?:\s*[:#]\s*|\s+)(.*)", re.I)


def _preprint(value):
    if match := _PAPER.fullmatch(value):
        year, month, number = match.groups()
        if year + month >= "0704" and len(number) == (4 if year < "15" else 5) and int(number):
            return "arxiv:" + year + month + "." + number
    if match := _LEGACY.fullmatch(value):
        archive, year, month, number = match.groups()
        if (year >= "91" or year + month < "0704") and int(number):
            return "arxiv:" + archive + "/" + year + month + number
    return ""


def _doi(value):
    value = value.rstrip(".,")
    if value.startswith("10.48550/arxiv."):
        return _preprint(value.removeprefix("10.48550/arxiv."))
    if _DOI.fullmatch(value) and value.partition("/")[2].strip("-._;()/+"):
        return "doi:" + value
    return ""


def _index_id(namespace, value):
    if namespace == "pmcid":
        value = value.removeprefix("pmc")
    if re.fullmatch(r"[0-9]{1,12}", value) and int(value):
        return f"{namespace}:{int(value)}"
    return ""


def _clean(value):
    try:
        text = unquote(value, errors="strict")
    except UnicodeError:
        return ""
    return text.lower().rstrip("/") if text.isascii() else ""


def _bare(value):
    """A raw fragment or query identifies a location within a cited work."""
    return _clean(re.split(r"[?#]", value, maxsplit=1)[0].rstrip())


def _numbered(value):
    # These namespaces end in digits. Locators and sentence punctuation
    # cannot distinguish two records. DOI suffixes have different rules.
    return _bare(value).rstrip(".,;")


def record(name, *, collection=False):
    """Recognize explicit IDs outside URLs, leaving ordinary record labels alone."""
    if collection:
        # Free-form notes may append a page or a comment. Their citations
        # are only used for duplicate exclusion, never to admit a claim.
        prefix = re.split(r"[,;]\s+|\s+\(", name, maxsplit=1)[0]
        if prefix != name and (key := record(prefix)):
            return key
    # Unwrap a citation as a whole, preserving punctuation inside it.
    # An ordinary book or document label still falls through unchanged.
    wrapped = name.rstrip(".,")
    if len(wrapped) > 2 and (wrapped[0], wrapped[-1]) in {("(", ")"), ("[", "]")}:
        name = wrapped[1:-1].strip()
    if found := _LABEL.fullmatch(name):
        kind, raw = found.groups()
        if kind.lower() == "doi":
            return _doi(_bare(raw))
        value = _numbered(raw)
        if kind.lower() == "arxiv":
            return _preprint(value)
        return _index_id("pmcid" if kind.lower() == "pmcid" else "pmid", value)
    if re.match(r"10\.[0-9]+/", name):
        return _doi(_bare(name))
    value = _numbered(name)
    if re.fullmatch(r"pmc[0-9]+", value):
        return _index_id("pmcid", value)
    return _preprint(value) or None


def resolved(host, path):
    """A locator can name the same record across different web hosts."""
    if host == "api.crossref.org" and path.startswith("/works/"):
        return _doi(_clean(path.removeprefix("/works/")))
    if host == "api.datacite.org" and path.startswith("/dois/"):
        return _doi(_clean(path.removeprefix("/dois/")))
    if host == "europepmc.org" and path.lower().startswith("/articles/pmc"):
        return _index_id("pmcid", path[len("/articles/"):].lower().rstrip("/"))
    if host == "europepmc.org" and path.lower().startswith("/article/med/"):
        return _index_id("pmid", path[len("/article/med/"):].rstrip("/"))
    publisher = re.fullmatch(r"/(?:doi/(?:[a-z]+/)?|articles?/)(10\.[0-9]+/.+)", path, re.I)
    if publisher:
        return _doi(_clean(publisher[1]))
    if host in _DOI_HOSTS:
        return _doi(_clean(path.removeprefix("/")))
    if host in _PREPRINT_HOSTS:
        parts = path.strip("/").split("/", 1)
        if len(parts) != 2 or parts[0] not in {"abs", "pdf", "html", "format", "src"}:
            return ""
        paper = _clean(parts[1])
        return _preprint(paper.removesuffix(".pdf") if parts[0] == "pdf" else paper)
    if host == "pubmed.ncbi.nlm.nih.gov":
        return _index_id("pmid", path.strip("/"))
    if host == "ncbi.nlm.nih.gov" and path.rstrip("/") in {"/pubmed", "/pmc/articles"}:
        return ""
    if host == "ncbi.nlm.nih.gov" and path.startswith("/pubmed/"):
        return _index_id("pmid", path[len("/pubmed/"):].rstrip("/"))
    for domain, prefix in (("pmc.ncbi.nlm.nih.gov", "/articles/"),
                           ("ncbi.nlm.nih.gov", "/pmc/articles/")):
        if host == domain and path.startswith(prefix):
            return _index_id("pmcid", path[len(prefix):].lower().rstrip("/"))
    return None
