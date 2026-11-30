from app.ingest import chunk_pages, load_pdf, parse_pdf


def test_parse_pdf_returns_numbered_pages(sample_pdf):
    pages = parse_pdf(sample_pdf.read_bytes())
    assert [p for p, _ in pages] == [1, 2, 3]
    assert "450 kW" in pages[0][1]


def test_chunks_keep_source_and_page(sample_pdf):
    chunks = load_pdf(sample_pdf, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 3
    assert all(c.source == "sample_datasheet.pdf" for c in chunks)
    assert {c.page for c in chunks} == {1, 2, 3}
    assert all(len(c.text) <= 200 for c in chunks)


def test_chunk_ids_are_unique_and_stable():
    pages = [(1, "alpha. " * 100), (2, "beta. " * 100)]
    a = chunk_pages(pages, "doc.pdf", 120, 10)
    b = chunk_pages(pages, "doc.pdf", 120, 10)
    assert len({c.id for c in a}) == len(a)
    assert [c.id for c in a] == [c.id for c in b]
