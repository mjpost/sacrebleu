"""Regression tests for filters using a WMT XML language-pair override."""

from sacrebleu.dataset.wmt_xml import WMTXMLDataset
from sacrebleu.utils import DATASETS, filter_subset, get_available_origlangs, get_available_subsets


def test_wmt_xml_filters_with_reference_override(tmp_path, monkeypatch):
    ds = WMTXMLDataset(
        "test-override",
        langpairs={"en-he": {"path": "test.xml", "refs": ["B"]}},
    )
    monkeypatch.setattr(ds, "_rawdir", str(tmp_path))
    monkeypatch.setitem(DATASETS, ds.name, ds)
    (tmp_path / "test.xml").write_text(
        """<dataset>
  <doc id="one" origlang="en" domain="news">
    <src lang="en"><seg id="1">first</seg></src>
    <ref lang="he" translator="B"><seg id="1">ref one</seg></ref>
  </doc>
  <doc id="two" origlang="he" domain="forum">
    <src lang="en"><seg id="1">second</seg></src>
    <ref lang="he" translator="B"><seg id="1">ref two</seg></ref>
  </doc>
</dataset>""",
        encoding="utf-8",
    )

    assert get_available_origlangs(ds.name, "en-he") == ["en", "he"]
    assert get_available_subsets(ds.name, "en-he") == ["forum", "news"]
    streams = [["first", "second"], ["ref one", "ref two"]]
    assert filter_subset(streams, ds.name, "en-he", "en", "news") == [["first"], ["ref one"]]
