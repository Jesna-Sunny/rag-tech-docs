def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["llm_provider"] == "fake"


def test_upload_and_ask(client, sample_pdf):
    with sample_pdf.open("rb") as f:
        r = client.post("/documents", files={"file": ("sample_datasheet.pdf", f, "application/pdf")})
    assert r.status_code == 201
    assert r.json()["pages"] == 3 and r.json()["chunks"] > 0
    assert client.get("/documents").json()["documents"] == ["sample_datasheet.pdf"]

    r = client.post("/ask", json={"question": "How often is the standby pump tested?"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["page"] == 3
    assert body["citations"][0]["source"] == "sample_datasheet.pdf"


def test_reupload_replaces_document(client, sample_pdf):
    for _ in range(2):
        with sample_pdf.open("rb") as f:
            client.post("/documents", files={"file": ("sample_datasheet.pdf", f, "application/pdf")})
    first = client.get("/health").json()["chunks"]
    with sample_pdf.open("rb") as f:
        client.post("/documents", files={"file": ("sample_datasheet.pdf", f, "application/pdf")})
    assert client.get("/health").json()["chunks"] == first


def test_delete_document(client, sample_pdf):
    with sample_pdf.open("rb") as f:
        client.post("/documents", files={"file": ("sample_datasheet.pdf", f, "application/pdf")})
    assert client.delete("/documents/sample_datasheet.pdf").status_code == 204
    assert client.get("/documents").json()["documents"] == []


def test_rejects_non_pdf(client):
    r = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_rejects_short_question(client):
    assert client.post("/ask", json={"question": "a"}).status_code == 422


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Technical Docs Assistant" in r.text
