"""Explicit citation identities survive editorial wrapping and record locators."""

import pytest

from test_research_identifiers import compare


@pytest.mark.parametrize(("primary", "check"), [
    ("Index of maps (PMID: 5760543)", "https://pubmed.ncbi.nlm.nih.gov/5760543/"),
    ("Proceedings, DOI:10.4901/Plate(2).", "https://doi.org/10.4901/plate(2)"),
    ("arXiv:2204.12345v2 [cs.DL]", "Published preprint arXiv:2204.12345"),
    ("https://a.example/print/a (arXiv:2204.12345v2)", "arXiv:2204.12345"),
    ("https://a.example/b DOI:10.4000/3.12", "https://doi.org/10.4000/3.12"),
    ("https://europepmc.org/articles/PMC407795", "PMCID: PMC407795"),
    ("http://maps.example/one (Land Register AB)", "Land Register AB, folio 3v"),
    ("C. Atlas, Book of Names, ch. VI", "C. Atlas, Book of Names, pp. 19–22"),
])
def test_annotated_reprints_are_excluded_in_both_directions(primary, check):
    assert compare(primary, check) == compare(check, primary) == "same_source"
    assert compare(primary, check, extra=("Register 81 | leaf 4",)) == "corroborated"


@pytest.mark.parametrize(("note", "check"), [
    ("See also Q. Journal (DOI:10.4000/Test.8), p. 55", "10.4000/test.8"),
    ("Copied page 3 from Author, My Register (1902).", "Author, My Register (1902), p. 9"),
    ("Read the article at https://arxiv.org/abs/2112.33333 in full", "arXiv:2112.33333"),
])
def test_earlier_notes_still_exclude(note, check):
    assert compare("Book 30", check, prior=(note,)) == "same_source"


@pytest.mark.parametrize("ambiguous", [
    "https://arxiv.org/abs/2112.33333 (arXiv:2112.33334)",
    "https://one.example/article and https://two.example/article",
    "Title (PMID 1234, PMID 1235)",
    "https://one.example/thing extra words",
    "https://one.example/thing (unknown)",
])
def test_malformed_or_conflicting_annotation_cannot_supply_a_source(ambiguous):
    assert compare("Book 30", ambiguous) == "unresolved"


def test_annotation_cannot_waive_shared_host_and_distinct_titles_survive():
    assert compare("https://a.example/1 (PMID 111)", "https://a.example/2 (PMID 112)") == "same_source"
    assert compare("Records Volume I, page 15", "Records Volume II, page 15") == "corroborated"
    assert compare("Title (PMID 111)", "Other title (PMID 112)") == "corroborated"


@pytest.mark.parametrize("note", [
    "DOI: 10.23456/rivers; pages 3–4",
    "DOI: 10.23456/rivers; PMID: 41777",
    "https://doi.org/10.23456/rivers (PMID: 41777)",
    "https://doi.org/10.23456/rivers and https://mirror.example/copy",
])
def test_multiple_previous_references_still_exclude_the_first(note):
    assert compare("Map 30", "DOI: 10.23456/rivers", prior=(note,)) == "same_source"


def test_do_not_drop_tails_or_titles():
    for malformed in ("PMID: 1234 5678", "PMID: 12345 wrong record"):
        assert compare("Map 30", malformed) == "unresolved"
    url = "https://doi.org/10.23456/rivers"
    assert compare(url, "DOI: 10.23456/rivers; p. 12") == "same_source"
    assert compare(url + " (The River Report)", "The River Report") == "same_source"
    assert compare("The River Report", url + " (The River Report)") == "same_source"


@pytest.mark.parametrize("label", ["Page 4 of The River Report", "Notes on page 7 in North Guide"])
def test_page_first_title_has_symmetric_identity(label):
    assert compare(label, label) == "same_source"
    title = label.split(" of ")[-1].split(" in ")[-1]
    assert compare(label, title) == compare(title, label) == "same_source"


def test_sources_sharing_an_annotated_title():
    primary = "https://archive.example/work (The River Report)"
    check = "The River Report (DOI: 10.23456/rivers)"
    assert compare(primary, check) == compare(check, primary) == "same_source"
    assert compare("Report 17", "https://archive.example/work (<record title>)") == "unresolved"
    assert compare("Tablebook, PMID: 121, column 5", "PMID: 212, fig. 6") == "corroborated"


@pytest.mark.parametrize(("first", "later"), [
    ("PMC123456 (PMID: 789012)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/"),
    ("2401.12345 (DOI: 10.23456/paper)", "https://arxiv.org/abs/2401.12345"),
    ("10.23456/rivers; PMID: 41777", "https://doi.org/10.23456/rivers"),
])
def test_bare_record_before_cross_reference_cannot_be_reused(first, later):
    assert compare("Other 22", later, prior=(first,)) == "same_source"


def test_printed_category_can_include_a_publication_year():
    primary = "A. Reader, Dock Rates. arXiv:2304.01793 [cs.DS] (2023)."
    assert compare(primary, "https://arxiv.org/abs/2304.01793v3") == "same_source"
    assert compare(primary, "https://arxiv.org/abs/2304.01739") == "corroborated"


def test_citation_links_retain_record_and_host():
    note = "Collected [Local study](https://pmc.ncbi.nlm.nih.gov/articles/PMC1234/) on Tuesday."
    assert compare("Register 32", "PMCID: PMC1234", prior=(note,)) == "same_source"
    assert compare("PMC1234", "Annual survey (2021) [PMC1234]") == "same_source"
    check = "[Visit counts](https://doi.org/10.12345/visits)"
    assert compare("DOI: 10.12345/visits", check) == "same_source"
    assert compare("DOI: 10.12345/roads", check) == "corroborated"
    assert compare("https://doi.org/10.12345/roads", check) == "same_source"
    assert compare("Register 9", "[Item](https://a.example/) [Book](https://b.example/)") == "unresolved"
    article = "Queues. Available from: https://pubmed.ncbi.nlm.nih.gov/7123/ (accessed 3 May 2024)."
    assert compare("PMID 7123", article) == "same_source"
    assert compare("PMID 7113", article) == "corroborated"
