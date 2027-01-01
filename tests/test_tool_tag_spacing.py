"""Regression tests for streamed [[TOOL:...]] chunk whitespace preservation."""
from sidecar.tools import StreamingToolTagFilter


def test_preserves_leading_spaces_across_chunks():
    f = StreamingToolTagFilter()
    v1, c1, s1 = f.feed('[[TOOL:ask_expert {"question": "How many 350 mm')
    assert v1 == "" and c1 == [] and s1 is True
    v2, c2, s2 = f.feed(' lengths fit into a 2.4 m rail?')
    assert v2 == "" and c2 == [] and s2 is True
    v3, c3, s3 = f.feed(' Ignore saw cuts."}]]')
    assert v3 == "" and s3 is True
    assert c3 == [
        ("ask_expert", {"question": "How many 350 mm lengths fit into a 2.4 m rail? Ignore saw cuts."})
    ]


def test_preserves_word_splits_without_inserting_spaces():
    f = StreamingToolTagFilter()
    v1, c1, _ = f.feed('[[TOOL:ask_')
    v2, c2, _ = f.feed('expert {"question": "What is 17 multiplied by')
    v3, c3, _ = f.feed(' 29?"}]]')
    assert v1 == "" and v2 == "" and v3 == ""
    assert c1 == [] and c2 == []
    assert c3 == [("ask_expert", {"question": "What is 17 multiplied by 29?"})]
