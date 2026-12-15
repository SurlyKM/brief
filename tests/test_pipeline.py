"""Unit tests for the pure logic. Run with:  python -m pytest tests"""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import prefilter, store, summarise  # noqa: E402

INTERESTS = yaml.safe_load((ROOT / "interests.yml").read_text())
TOPICS = prefilter.compile_topics(INTERESTS["topics"])
LABELS = [t["label"] for t in INTERESTS["topics"]]


def item(title, text="", bonus=0):
    return {"title": title, "text": text, "bonus": bonus, "published": "2026-10-30T00:00:00+00:00"}


def test_irrelevant_item_scores_zero_even_with_bonus():
    score, labels = prefilter.score_item(item("Sourdough tips", "flour and water", bonus=5), TOPICS)
    assert score == 0 and labels == []


def test_whole_word_matching():
    # 'rop' and 'vr' must not match inside 'property' or 'every'
    score, _ = prefilter.score_item(item("Every property matters"), TOPICS)
    assert score == 0


def test_macos_exploit_scores_high_and_tags_topics():
    score, labels = prefilter.score_item(
        item("macOS XNU use-after-free exploit", "sandbox escape", bonus=3), TOPICS)
    assert score > 10
    assert "Exploits" in labels and "macOS and iOS" in labels


def test_parse_response_validates_and_cleans():
    raw = ('Here you go: [{"id":"a","relevance":15,"topics":["Exploits","Bogus"],'
           '"summary":"One — two.","takeaway":"Learn this."},'
           '{"id":"zzz","relevance":9,"topics":[],"summary":"x","takeaway":"y"}]')
    out = summarise.parse_response(raw, {"a"}, set(LABELS))
    assert set(out) == {"a"}                       # unknown id ignored
    assert out["a"]["relevance"] == 10             # clamped
    assert out["a"]["topics"] == ["Exploits"]      # bogus topic dropped
    assert "—" not in out["a"]["summary"]     # dash removed


def test_parse_response_rejects_non_json():
    with pytest.raises(ValueError):
        summarise.parse_response("sorry, no", {"a"}, set(LABELS))


def test_select_for_edition_ranks_caps_and_limits_papers():
    def mk(i, rel, kind):
        return {"id": str(i), "relevance": rel, "kind": kind,
                "published": f"2026-10-30T0{i}:00:00+00:00"}
    items = [mk(1, 9, "paper"), mk(2, 8, "paper"), mk(3, 7, "paper"),
             mk(4, 5, "article"), mk(5, 6, "article")]
    picked = store.select_for_edition(items, cap=4, max_papers=2)
    assert [i["id"] for i in picked] == ["1", "2", "5", "4"]


def test_seen_pruning(tmp_path):
    store.save_seen(tmp_path, {"old": "2026-01-01", "new": "2026-10-29"}, "2026-10-30")
    assert set(store.load_seen(tmp_path)) == {"new"}


# ---- model calls, with a stand-in client (no network) ----

class FakeBlock:
    def __init__(self, text):
        self.type, self.text = "text", text


class FakeResp:
    def __init__(self, text, stop="end_turn"):
        self.content = [FakeBlock(text)]
        self.stop_reason = stop
        self.usage = type("U", (), {"output_tokens": 123})()


class FakeClient:
    """Answers like the API. Any batch bigger than `cut_above` comes back
    cut off part way, the way the 3000 token limit did."""
    def __init__(self, cut_above=99):
        self.cut_above, self.calls = cut_above, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        prompt = kw["messages"][0]["content"]
        ids = [line.split('"')[1] for line in prompt.splitlines()
               if line.startswith("<article id=")]
        rows = [{"id": i, "relevance": 7, "topics": ["Exploits"],
                 "summary": 'A "quoted" finding. Second sentence.',
                 "takeaway": "Learn this."} for i in ids]
        text = json.dumps({"articles": rows})
        if len(ids) > self.cut_above:
            return FakeResp(text[: len(text) - 40], stop="max_tokens")
        return FakeResp(text)


def batch_items(n):
    return [{"id": f"p{n_}", "title": f"Paper {n_}", "source": "arXiv",
             "text": "agent harness jailbreak"} for n_ in range(n)]


def test_analyse_sends_structured_output_and_effort():
    client = FakeClient()
    out = summarise.analyse(batch_items(8), LABELS, 8, client)
    assert len(out) == 8
    kw = client.calls[0]
    assert kw["max_tokens"] >= 16000
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["output_config"]["effort"] == "medium"
    assert out["p0"]["summary"].startswith('A "quoted" finding')   # quotes survive


def test_cut_off_batch_is_split_and_nothing_is_lost(capsys):
    client = FakeClient(cut_above=3)      # only batches of 3 or fewer fit
    out = summarise.analyse(batch_items(8), LABELS, 8, client)
    assert set(out) == {f"p{i}" for i in range(8)}
    assert "cut off" in capsys.readouterr().err


def test_single_bad_article_only_loses_itself():
    client = FakeClient(cut_above=0)      # every reply cut off
    out = summarise.analyse(batch_items(2), LABELS, 8, client)
    assert out == {}
    assert len(client.calls) == 3         # whole batch, then each half once


def test_reproduces_old_failure_signature():
    """The old reader on a reply cut off in the 8th article gave exactly the
    error in the 15 Dec log; the new reader refuses it cleanly as a ValueError."""
    rows = [json.dumps({"id": f"p{i}", "relevance": 7, "topics": ["Exploits"],
                        "summary": "s " * 200, "takeaway": "t"}) for i in range(8)]
    raw = "[\n" + ",\n".join(rows) + "\n]"
    cut = raw[: raw.rindex("summary") + 30]
    with pytest.raises(ValueError, match="line 9"):
        summarise.parse_response(cut, {f"p{i}" for i in range(8)}, set(LABELS))


def test_effort_can_be_changed_without_code(monkeypatch):
    monkeypatch.setenv("FEED_EFFORT", "low")
    client = FakeClient()
    summarise.analyse(batch_items(1), LABELS, 8, client)
    assert client.calls[0]["output_config"]["effort"] == "low"


# ---- plural matching and the AI research topic ----

def test_plurals_match_but_count_once():
    s_one, labels = prefilter.score_item(item("Large language models (LLMs) as agents"), TOPICS)
    assert "AI and ML" in labels
    # 'llm' and 'llms' are the same keyword, so they count once
    a, _ = prefilter.score_item(item("LLM"), TOPICS)
    b, _ = prefilter.score_item(item("LLM and LLMs"), TOPICS)
    assert a == b > 0


def test_harness_paper_reaches_the_shortlist_topics():
    score, labels = prefilter.score_item(
        item("An agentic coding harness with tool calling",
             "We evaluate large language models on SWE-bench."), TOPICS)
    assert "AI research" in labels and "AI and ML" in labels
    assert score >= 11          # was 0 before: "agentic", "harness" and plurals all missed


def test_plural_does_not_break_whole_word_matching():
    score, _ = prefilter.score_item(item("Every property and ragged edges"), TOPICS)
    assert score == 0


# ---- Hugging Face Daily Papers ----

from datetime import datetime, timezone  # noqa: E402
from pipeline import fetch  # noqa: E402

CUTOFF = datetime(2026, 12, 8, tzinfo=timezone.utc)

HF_SAMPLE = [
    {"paper": {"id": "2612.01234", "title": "Better  harnesses\nfor agents",
               "summary": "<p>We study agent harnesses.</p>", "upvotes": 42,
               "publishedAt": "2026-12-10T00:00:00.000Z"},
     "publishedAt": "2026-12-14T09:00:00.000Z", "title": "Better harnesses for agents"},
    {"paper": {"id": "2612.09999v2", "title": "Versioned id", "summary": "x",
               "upvotes": 3}, "publishedAt": "2026-12-14T09:00:00Z"},
    {"paper": {"id": "2611.00001", "title": "Too old", "summary": "x", "upvotes": 99},
     "publishedAt": "2026-11-01T00:00:00Z"},
    {"paper": {"id": "not-an-arxiv-id", "title": "No id", "summary": "x"},
     "publishedAt": "2026-12-14T00:00:00Z"},
    "garbage",
]


def test_hf_papers_parse_into_arxiv_items():
    items, skipped = fetch.parse_hf_papers(HF_SAMPLE, CUTOFF)
    assert [i["url"] for i in items] == ["https://arxiv.org/abs/2612.01234",
                                         "https://arxiv.org/abs/2612.09999"]
    first = items[0]
    assert first["title"] == "Better harnesses for agents"
    assert first["text"] == "We study agent harnesses."
    assert first["kind"] == "paper" and first["source"] == "Hugging Face Papers"
    assert first["bonus"] == 3                     # 42 upvotes, capped at 3
    assert items[1]["bonus"] == 0
    assert skipped == 2                            # bad id and non-dict entry


def test_hf_paper_has_same_id_as_arxiv_copy_and_dedupe_keeps_one():
    hf, _ = fetch.parse_hf_papers(HF_SAMPLE[:1], CUTOFF)
    arxiv_link = fetch.canonical_arxiv_url("http://arxiv.org/abs/2612.01234v1")
    arxiv_copy = {"id": fetch.item_id(arxiv_link), "source": "arXiv cs.AI", "bonus": 0}
    assert arxiv_copy["id"] == hf[0]["id"]
    kept = fetch.dedupe([arxiv_copy, hf[0]])
    assert len(kept) == 1 and kept[0]["source"] == "Hugging Face Papers"


def test_hf_unexpected_format_is_harmless():
    assert fetch.parse_hf_papers({"error": "nope"}, CUTOFF) == ([], 0)


# ---- arXiv date-range fetch ----

from datetime import timedelta  # noqa: E402

ARXIV_CATS = ["cs.CR", "cs.AI", "cs.CL"]


def arxiv_feed_xml(entries, total):
    body = "".join(
        f"""<entry><id>http://arxiv.org/abs/{pid}v1</id>
        <published>{pub}</published><title>T {pid}</title><summary>S {pid}</summary>
        <arxiv:primary_category term="{prim}"/>
        {''.join(f'<category term="{c}"/>' for c in cats)}</entry>"""
        for pid, pub, prim, cats in entries)
    return f"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
      <opensearch:totalResults>{total}</opensearch:totalResults>{body}</feed>"""


def test_arxiv_query_covers_all_categories_and_window():
    end = datetime(2026, 12, 15, 21, 0, tzinfo=timezone.utc)
    q = fetch.arxiv_query(["cs.CR", "cs.AI"], end - timedelta(hours=96), end)
    assert q == "(cat:cs.CR OR cat:cs.AI) AND submittedDate:[202612112100 TO 202612152100]"


def test_arxiv_fetch_pages_labels_and_dedupes(monkeypatch):
    import feedparser
    pages = [
        arxiv_feed_xml([("2612.00001", "2026-12-15T10:00:00Z", "cs.CL", ["cs.CL", "cs.AI"]),
                        ("2612.00002", "2026-12-15T09:00:00Z", "cs.CV", ["cs.CV", "cs.AI"])], 3),
        arxiv_feed_xml([("2612.00001", "2026-12-15T10:00:00Z", "cs.CL", ["cs.CL"]),
                        ("2612.00003", "2026-12-14T09:00:00Z", "cs.CR", ["cs.CR"])], 3),
    ]
    urls = []

    def fake_parse(url, name, attempts=3, wait=10):
        urls.append(url)
        return feedparser.parse(pages[len(urls) - 1])

    monkeypatch.setattr(fetch, "parse_feed", fake_parse)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    now = datetime(2026, 12, 15, 21, 0, tzinfo=timezone.utc)
    cfg = {"categories": ARXIV_CATS, "window_hours": 96, "page_size": 2}
    items = fetch.fetch_arxiv(cfg, now - timedelta(hours=168), now=now)
    assert len(urls) == 2 and "start=0" in urls[0] and "start=2" in urls[1]
    assert "submittedDate" in urls[0]
    by_url = {i["url"]: i for i in items}
    assert set(by_url) == {f"https://arxiv.org/abs/2612.0000{n}" for n in (1, 2, 3)}
    assert by_url["https://arxiv.org/abs/2612.00001"]["source"] == "arXiv cs.CL"   # primary
    assert by_url["https://arxiv.org/abs/2612.00002"]["source"] == "arXiv cs.AI"   # cross-list
    assert by_url["https://arxiv.org/abs/2612.00003"]["source"] == "arXiv cs.CR"


def test_arxiv_fetch_stops_at_max_total(monkeypatch):
    import feedparser
    calls = []

    def fake_parse(url, name, attempts=3, wait=10):
        calls.append(url)
        n = len(calls)
        return feedparser.parse(arxiv_feed_xml(
            [(f"2612.0{n}001", "2026-12-15T10:00:00Z", "cs.AI", ["cs.AI"]),
             (f"2612.0{n}002", "2026-12-15T10:00:00Z", "cs.AI", ["cs.AI"])], 100))

    monkeypatch.setattr(fetch, "parse_feed", fake_parse)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    now = datetime(2026, 12, 15, 21, 0, tzinfo=timezone.utc)
    cfg = {"categories": ARXIV_CATS, "page_size": 2, "max_total": 4}
    items = fetch.fetch_arxiv(cfg, now - timedelta(hours=168), now=now)
    assert len(calls) == 2 and len(items) == 4
