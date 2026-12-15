"""Entry point. Run with:  python -m pipeline.main

Flow: fetch -> skip already-seen -> keyword shortlist -> model analysis ->
filter by relevance -> add carried-over papers -> save edition -> update index.

Testing flags (no network or API key needed):
    --fixture FILE   read raw items from a JSON file instead of fetching
    --fake-llm       use a fake analyser instead of the real model
    --data-dir DIR   write output somewhere other than docs/data
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from . import fetch, prefilter, store, summarise

ROOT = Path(__file__).resolve().parent.parent


def log(msg):
    print(msg, file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture")
    ap.add_argument("--fake-llm", action="store_true")
    ap.add_argument("--data-dir", default=str(ROOT / "docs" / "data"))
    args = ap.parse_args()

    sources = yaml.safe_load((ROOT / "sources.yml").read_text())
    interests = yaml.safe_load((ROOT / "interests.yml").read_text())
    sel = interests["selection"]
    topics = prefilter.compile_topics(interests["topics"])
    labels = [t["label"] for t in interests["topics"]]

    now = datetime.now(timezone.utc)
    today = now.date().isoformat()          # UTC, only used to age out seen.json
    cutoff = now - timedelta(hours=sources.get("lookback_hours", 72))

    # One-off conversion of the old per-Sydney-day files, if any remain.
    moved = store.migrate_legacy(args.data_dir)
    if moved:
        log(f"migrated {moved} old day files to editions")

    # 1. Fetch
    if args.fixture:
        raw = json.loads(Path(args.fixture).read_text())
    else:
        raw = fetch.fetch_arxiv(sources.get("arxiv", {}), cutoff)
        raw += fetch.fetch_feeds(sources.get("feeds", []), cutoff)
        raw += fetch.fetch_hf_papers(sources.get("huggingface_papers"), cutoff)
    raw = fetch.dedupe(raw)
    log(f"fetched {len(raw)} items")

    # 2. Drop anything already processed on an earlier run
    seen = store.load_seen(args.data_dir)
    fresh = [i for i in raw if i["id"] not in seen]
    log(f"{len(fresh)} not seen before")

    # 3. Cheap local shortlist
    per_kind = sel.get("candidates_per_kind")
    if sel.get("candidates_papers") or sel.get("candidates_articles"):
        per_kind = {"paper": sel.get("candidates_papers", per_kind or 0),
                    "article": sel.get("candidates_articles", per_kind or 0)}
    short = prefilter.shortlist(fresh, topics, sel["candidates_per_run"], per_kind)
    n_papers = sum(1 for s in short if s["kind"] == "paper")
    log(f"{len(short)} shortlisted for analysis ({n_papers} papers, {len(short) - n_papers} articles)")
    # 4. Model analysis
    if not short:
        analysis = {}                     # nothing new; carried papers may still publish
    elif args.fake_llm:
        analysis = summarise.fake_analyse(short, labels)
    else:
        analysis = summarise.analyse(
            short, labels, sel["batch_size"], summarise.make_client(),
            workers=sel.get("parallel_batches", 2),
        )

    # 5. Keep only items that clear the relevance bar
    keep, scored_ids = [], []
    for it in short:
        a = analysis.get(it["id"])
        if a is None:
            continue                      # model failed: retry next run
        scored_ids.append(it["id"])
        if a["relevance"] >= sel["min_relevance"]:
            keep.append({
                "id": it["id"], "title": it["title"], "url": it["url"],
                "source": it["source"], "kind": it["kind"],
                "published": it["published"], "topics": a["topics"],
                "relevance": a["relevance"], "summary": a["summary"],
                "takeaway": a["takeaway"],
            })
    log(f"{len(keep)} cleared the relevance bar ({len(scored_ids)} scored)")

    # 6. Add strong papers that missed out on recent editions. They already
    #    have a score and summary, so they cost nothing to consider again.
    carry_hours = sel.get("carry_over_hours", 48)
    new_ids = {k["id"] for k in keep}
    carried = [c for c in store.load_carry(args.data_dir, now, carry_hours)
               if c["id"] not in new_ids]
    if carried:
        log(f"{len(carried)} carried over from earlier runs")

    # 7. Save this run as one edition
    pool = keep + carried
    picked = store.select_for_edition(pool, sel["max_items_per_run"],
                                      sel.get("max_papers_per_run"))
    picked_ids = {p["id"] for p in picked}
    n_carry = store.save_carry(args.data_dir, [p for p in pool if p["id"] not in picked_ids],
                               now, sel.get("carry_over_min", 7), carry_hours)
    picked = [{k: v for k, v in p.items() if k != "carried_at"} for p in picked]
    eid = store.write_edition(args.data_dir, now, picked)
    log(f"{n_carry} strong papers held over for the next run")
    for i in scored_ids:
        seen[i] = today
    store.save_seen(args.data_dir, seen, today)
    store.rebuild_index(args.data_dir, labels)
    log(f"edition {eid}: {len(picked)} stories" if eid else "no stories this run, nothing published")


if __name__ == "__main__":
    main()
