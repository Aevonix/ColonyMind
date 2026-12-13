"""A stable record can follow a claim across different hosts and representations."""
from types import SimpleNamespace

import pytest

from colonymind.mind import research_replication as replication
from colonymind.mind.research_review import Report


def compare(first, second, *, prior=(), extra=(), finding="17 boxes"):
    step = SimpleNamespace(context={replication.ROLE: replication.PRIMARY}, hermes_ref="one")
    claim = Report("17 boxes", first + " | table 1")
    verifier = Report(finding, evidence_items=(second + " | table 2", *extra))
    return replication.compare([step], claim, verifier, "two", prior_evidence=prior)


@pytest.mark.parametrize(("left", "right"), [
    ("DOI: 10.12345/box-8", "https://doi.org/10.12345/BOX-8?part=two"),
    ("10.12345/box-8", "http://dx.doi.org/10.12345/box%2D8"),
    ("https://a.example/doi/full/10.12345/BOX-8", "https://b.example/article/10.12345/box-8"),
    ("doi:10.12345/boxes.17", "https://api.crossref.org/works/10.12345/boxes.17"),
    ("doi:10.12345/boxes.17", "https://api.datacite.org/dois/10.12345/boxes.17"),
    ("arXiv:2407.01234v4", "https://arxiv.org/pdf/2407.01234v1.pdf"),
    ("arXiv:hep-th/9912001", "https://arxiv.org/abs/hep-th/9912001v2"),
    ("https://doi.org/10.48550/arxiv.2407.01234", "https://ar5iv.labs.arxiv.org/html/2407.01234"),
    ("PubMed ID: 91001234", "https://pubmed.ncbi.nlm.nih.gov/91001234/"),
    ("PMID:91001234", "https://europepmc.org/article/MED/91001234"),
    ("https://www.ncbi.nlm.nih.gov/pubmed/91001234", "PMID 91001234"),
    ("PMCID:PMC9012345", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9012345/"),
    ("PMC9012345", "https://ncbi.nlm.nih.gov/pmc/articles/PMC9012345/"),
    ("https://arxiv.org/abs/2407.01234", "https://arxiv.org/abs/2407.01235"),
    ("https://doi.org/10.12345/one", "https://doi.org/10.12345/two"),
    ("https://publisher.example/article/10.12345/first", "https://publisher.example/article/10.12345/second"),
])
def test_reuse_in_either_direction(left, right):
    assert compare(left, right) == "same_source"
    assert compare(right, left) == "same_source"
    assert compare(left, right, finding="18 boxes") == "same_source"
    assert compare(left, right, extra=("Survey register | sheet 4",)) == "corroborated"


@pytest.mark.parametrize("identifier", [
    "https://doi.org/", "https://arxiv.org/abs/2413.01234", "arXiv:2407.1234",
    "https://www.ncbi.nlm.nih.gov/pubmed", "PubMed ID: not supplied", "PMID 0",
    "DOI: 10.12345/", "https://doi.org/10.12345/%FF", "https://pubmed.ncbi.nlm.nih.gov/?term=boxes",
])
def test_missing_or_malformed_record_cannot_support(identifier):
    assert compare("Book 17", identifier) == "unresolved"
    assert compare(identifier, "Book 17") == "unresolved"


@pytest.mark.parametrize(("note", "url"), [
    ("DOI: 10.12345/copper-3, appendix", "https://doi.org/10.12345/copper-3"),
    ("arXiv:2407.01234 (p. 9)", "https://arxiv.org/html/2407.01234v2"),
    ("PMID 91001234, second paragraph", "https://www.ncbi.nlm.nih.gov/pubmed/91001234"),
])
def test_collection_reference_is_exclusion_only(note, url):
    assert compare("Book 17", url, prior=(note,)) == "same_source"
    assert compare("Book 17", url, prior=(note,), extra=("Book 18 | line 7",)) == "corroborated"


def test_distinct_explicit_ids_and_significant_suffix_punctuation():
    assert compare("DOI:10.12345/part-1", "DOI:10.12345/part.1") == "corroborated"
    assert compare("PMID 91001234", "PMID 91001235", finding="16 boxes") == "conflict"
    assert compare("https://one.example/paper", "https://two.example/paper") == "corroborated"
    assert compare("Record 17", "Record #17") == "same_source"
