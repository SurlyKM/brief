"""Step 2: cheap keyword scoring, so we only pay to analyse likely matches.

This runs locally with no model call. The model makes the real relevance
judgement later; this step just throws away obvious misses (hundreds of
arXiv papers a day) and ranks the rest.
"""
import re


def compile_topics(topics):
    """Turn each topic's keyword list into one case-insensitive regex.

    The lookarounds make matches whole-word, so 'rop' does not fire on
    'property' and 'vr' does not fire on 'every'. A plural 's' or 'es' is
    also accepted, so 'llm' matches 'LLMs' and 'large language model'
    matches 'large language models'. Each keyword is its own capture group,
    so a singular and a plural of the same word count as one keyword.
    """
    compiled = []
    for t in topics:
        keywords = [k.lower() for k in t["keywords"]]
        patterns = [
            r"(?<![\w])(" + re.escape(k) + r")(?:s|es)?(?![\w])"
            for k in keywords
        ]
        compiled.append({
            "label": t["label"],
            "weight": t.get("weight", 1),
            "keywords": keywords,
            "regex": re.compile("|".join(patterns), re.IGNORECASE),
        })
    return compiled


def matched_keywords(topic, text):
    """The set of distinct keywords from one topic found in the text."""
    found = set()
    for groups in topic["regex"].findall(text):
        if isinstance(groups, str):       # a topic with a single keyword
            groups = (groups,)
        for i, g in enumerate(groups):
            if g:
                found.add(topic["keywords"][i])
                break
    return found


def score_item(item, topics):
    """Return (score, matched_topic_labels).

    Per topic: number of distinct keywords found, capped at 3, times the topic
    weight. Title hits count double because titles are more deliberate than
    body text. The source bonus only applies if something matched at all.
    """
    title = item["title"].lower()
    body = item["text"].lower()
    total, labels = 0, []
    for t in topics:
        in_title = matched_keywords(t, title)
        in_body = matched_keywords(t, body)
        hits = len(in_title) * 2 + len(in_body - in_title)
        if hits:
            total += t["weight"] * min(hits, 3)
            labels.append(t["label"])
    if total == 0:
        return 0, []
    return total + item.get("bonus", 0), labels


def shortlist(items, topics, limit, per_kind=None):
    """Score everything, drop zero-scorers, return the best candidates.

    With per_kind set, papers and articles each get their own quota, so one
    kind (for example a chatty blog with a source bonus) cannot crowd the
    other out of the shortlist. per_kind is either one number for both, or
    {"paper": n, "article": m}.
    """
    scored = []
    for it in items:
        s, labels = score_item(it, topics)
        if s > 0:
            scored.append({**it, "prefilter": s, "hint_topics": labels})
    scored.sort(key=lambda x: (x["prefilter"], x["published"]), reverse=True)
    if not per_kind:
        return scored[:limit]
    if not isinstance(per_kind, dict):
        per_kind = {"paper": per_kind, "article": per_kind}
    picked = []
    for kind in ("paper", "article"):
        picked += [s for s in scored if s["kind"] == kind][:per_kind.get(kind, 0)]
    return picked
