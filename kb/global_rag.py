"""Stretch / Bonus — GraphRAG Global Summaries using Louvain community detection.

Partitions the knowledge graph into communities (networkx.community.louvain_communities),
summarizes each community once with the fast model, and answers corpus-wide aggregation
questions by map-reducing over those community summaries (Edge et al., 2024).

    python -m kb.global_rag --build
    python -m kb.global_rag --eval-aggregation
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import networkx as nx

from . import benchmark, config, llm
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load as load_graph

SUMMARY_FILE = config.OUT / "community_summaries.json"
SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}

COMMUNITY_SYSTEM = """You summarize one topic community from a Graph Nexus SDK knowledge graph.
Using ONLY the provided graph facts and page summaries, reply with one JSON object and nothing else:
{"title": "<short community title>",
 "summary": "<3-5 sentence overview of what this community covers>",
 "key_facts": ["<concise self-contained fact with [source-slug]>", ...]}
Keep exact API names, options, defaults, limitations, and [slug] citations. Maximum 12 key_facts."""

MAP_SYSTEM = """You evaluate whether a community summary helps answer a user question about Graph Nexus.
Reply with one JSON object and nothing else:
{"score": <integer 0 to 10>, "points": ["<relevant fact with [slug]>", ...]}
Give score 0 and empty points if the community is not relevant to the question."""


def _node_label(g: nx.MultiDiGraph, n: str) -> str:
    return g.nodes[n].get("label", n)


def build_communities(min_size: int = 3, seed: int = 42) -> dict:
    g = load_graph()
    ug = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") not in SKIP_RELATIONS:
            ug.add_edge(u, v)

    raw_comms = sorted(nx.community.louvain_communities(ug, seed=seed), key=len, reverse=True)
    comms = [sorted(c) for c in raw_comms if len(c) >= min_size]

    notes_path = config.OUT / "page_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}

    llm.reset_usage()
    items = []
    for cid, members in enumerate(comms):
        member_set = set(members)
        page_slugs = sorted(m[len("page:"):] for m in members if m.startswith("page:"))
        entity_labels = sorted(
            f"{_node_label(g, m)} ({g.nodes[m].get('type')})"
            for m in members
            if not m.startswith("page:")
        )[:40]

        llm_facts = []
        det_facts = []
        seen = set()
        for u, v, d in g.edges(data=True):
            if u not in member_set and v not in member_set:
                continue
            rel = d.get("relation", "")
            if rel in SKIP_RELATIONS:
                continue
            key = (u, v, rel, d.get("source", ""))
            if key in seen:
                continue
            seen.add(key)
            if d.get("layer") == "llm":
                llm_facts.append(
                    f'- {_node_label(g, u)} -[{rel}]-> {_node_label(g, v)} [{d.get("source", "")}] "{d.get("evidence", "")}"'
                )
            elif u in member_set and v in member_set and rel in ("MENTIONS", "MENTIONED_IN"):
                det_facts.append(f"- {_node_label(g, u)} -[{rel}]-> {_node_label(g, v)}")

        page_lines = [
            f"- [{s}] {notes[s]['summary']}"
            for s in page_slugs[:20]
            if s in notes and notes[s].get("summary")
        ]
        prompt = (
            f"Community #{cid} ({len(members)} nodes)\n"
            f"Member pages ({len(page_slugs)}): {', '.join(page_slugs[:25])}\n"
            f"Key entities/symbols: {', '.join(entity_labels)}\n\n"
            f"Page summaries:\n" + ("\n".join(page_lines) or "- (none)") + "\n\n"
            f"Semantic triples:\n" + ("\n".join(llm_facts[:60]) or "- (none)") + "\n\n"
            f"Internal mentions:\n" + ("\n".join(det_facts[:25]) or "- (none)")
        )
        raw = llm.chat(prompt, system=COMMUNITY_SYSTEM, tier="fast", max_tokens=700)
        parsed = llm.parse_json(raw, default={})
        if not isinstance(parsed, dict):
            parsed = {}
        items.append({
            "id": cid,
            "size": len(members),
            "pages": page_slugs,
            "title": str(parsed.get("title") or f"Community {cid}").strip(),
            "summary": str(parsed.get("summary") or "").strip(),
            "key_facts": [str(f).strip() for f in (parsed.get("key_facts") or []) if str(f).strip()],
        })

    u = llm.reset_usage()
    payload = {
        "communities_total": len(raw_comms),
        "communities_summarized": len(items),
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "llm_seconds": round(u.seconds, 1),
        "cost_usd": round(u.cost_usd(), 4),
        "communities": items,
    }
    SUMMARY_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _load_communities() -> dict:
    if not SUMMARY_FILE.exists():
        return build_communities()
    return json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))


def answer(question: str, top_k: int = 5) -> dict:
    data = _load_communities()
    mapped = []
    for c in data["communities"]:
        c_text = (
            f"Community #{c['id']}: {c['title']}\n"
            f"Pages: {', '.join(c['pages'])}\n"
            f"Summary: {c['summary']}\n"
            f"Key facts:\n" + "\n".join(f"- {f}" for f in c["key_facts"])
        )
        raw = llm.chat(
            f"Question: {question}\n\n{c_text}",
            system=MAP_SYSTEM,
            tier="fast",
            max_tokens=400,
        )
        res = llm.parse_json(raw, default={})
        if not isinstance(res, dict):
            res = {}
        try:
            score = int(float(res.get("score", 0)))
        except (TypeError, ValueError):
            score = 0
        points = [str(p).strip() for p in (res.get("points") or []) if str(p).strip()]
        if score > 0 and points:
            mapped.append((score, c, points))

    mapped.sort(key=lambda x: (-x[0], x[1]["id"]))
    kept = mapped[:top_k]
    blocks = []
    used_ids = []
    for score, c, points in kept:
        used_ids.append(c["id"])
        blocks.append(
            f"[Community #{c['id']}: {c['title']} (relevance {score}/10)]\n"
            f"Summary: {c['summary']}\n"
            f"Relevant points:\n" + "\n".join(f"- {p}" for p in points) + "\n"
            f"All community key facts:\n" + "\n".join(f"- {f}" for f in c["key_facts"])
        )
    context = "\n\n".join(blocks) if blocks else "No relevant community summaries found."
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    for _, c, _ in kept:
        for s in c["pages"]:
            if s in known and s not in cited:
                cited.append(s)
    ans = generate(question, context)
    return {
        "answer": ans,
        "pages": list(dict.fromkeys(cited)),
        "communities_used": used_ids,
        "context_tokens": llm.approx_tokens(context),
    }


def eval_aggregation() -> list[dict]:
    qs = [q for q in benchmark.load_questions() if q["type"] == "aggregation"]
    results = []
    for q in qs:
        llm.reset_usage()
        out = answer(q["question"])
        u = llm.reset_usage()
        verdict = benchmark.judge(q, out["answer"])
        llm.reset_usage()
        results.append({
            "id": q["id"],
            "question": q["question"],
            "score": verdict["score"],
            "reason": verdict["reason"],
            "recall": benchmark.page_recall(out["pages"], q["gold_pages"]),
            "calls": u.calls,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "llm_seconds": round(u.seconds, 2),
            "cost_usd": round(u.cost_usd(), 5),
            "communities_used": out["communities_used"],
            "answer": out["answer"],
        })
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval-aggregation", action="store_true")
    ap.add_argument("question", nargs="*")
    args = ap.parse_args()
    if args.build:
        stats = build_communities()
        print(json.dumps({k: v for k, v in stats.items() if k != "communities"}, indent=2))
    elif args.eval_aggregation:
        print(json.dumps(eval_aggregation(), indent=2, ensure_ascii=False))
    elif args.question:
        print(json.dumps(answer(" ".join(args.question)), indent=2, ensure_ascii=False))
