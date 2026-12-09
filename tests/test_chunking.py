from shirube.chunking import chunk_documents


def test_structure_chunks_have_stable_section_ids(chunks):
    ids = {c.chunk_id for c in chunks}
    assert len(chunks) == 77
    for expected in ("travel:a6", "remote-work:a3", "helpdesk-faq:q4", "childcare:s1", "work-rules:intro"):
        assert expected in ids


def test_tables_are_not_split_from_their_header(chunks):
    a6 = next(c for c in chunks if c.chunk_id == "travel:a6")
    assert "| 区分 |" in a6.text and "12,000円" in a6.text
    assert "第6条" in a6.path()


def test_chunks_respect_max_size(chunks):
    assert max(len(c.text) for c in chunks) <= 700


def test_fixed_size_chunks_record_overlapping_sections(docs):
    fixed = chunk_documents(docs, "fixed", size=300, overlap=60)
    assert all(c.sections() for c in fixed)
    assert any(len(c.sections()) > 1 for c in fixed)  # 節の境目をまたぐ
    assert all(len(c.text) <= 300 for c in fixed)


def test_contact_comes_from_front_matter(chunks):
    a6 = next(c for c in chunks if c.chunk_id == "travel:a6")
    assert a6.contact  # 担当部署・連絡先
