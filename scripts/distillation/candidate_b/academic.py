"""Curate math, factual and document examples without using any benchmark supervision."""

import random
import re
from urllib.parse import urlsplit

from records import digest, source

STOP = set(
    (
        "should could ought this these those that there their whose because "
        "which answer about first above other point would where please "
        "between each select what known means after before using called every"
    ).split()
)


def normalized(value):
    return re.sub(r"[\s$]|\\(?:left|right|displaystyle|[(),;!\[\]])", "", value).replace(
        "dfrac", "frac"
    )


def use_math(s, i, r):
    q = r["problem"].strip()
    answer = r["messages"][-1].get("content") or ""
    expected = r["expected_answer"]
    if not isinstance(expected, str) or not q or not answer or len(answer) > 4700:
        return s.reject("no_reference")
    if r["license"] not in ("cc-by-4.0", "cc-by-sa-4.0"):
        return s.reject("license")
    found = answer.rfind(r"\boxed{")
    if found < 0 or chr(96) * 3 in answer:
        return s.reject("answer_type")
    bracket = 1
    field = []
    for ch in answer[found + 7 :]:
        bracket += int(ch == "{") - int(ch == "}")
        if not bracket:
            break
        field.append(ch)
    if bracket or not field or normalized("".join(field)) != normalized(expected):
        return s.reject("math_conflict")
    return s.qa(
        r["uuid"],
        r.get("url") or q,
        q,
        answer,
        verified=True,
        tag="boxed",
        extra={"license": r["license"], "source": r["source"]},
        answer_max=1200,
    )


def choice(s, i, family, stem, options, correct, tag, semantic=None, anchors=None):
    if len(set(options)) != len(options) or len(stem) < 18 or any(not x.strip() for x in options):
        return s.reject("ambiguous_options")
    order = list(range(len(options)))
    random.Random(51937 + i).shuffle(order)
    labels = [chr(65 + n) for n in range(len(order))]
    q = stem + "\n" + "\n".join(f"{k}. {options[j]}" for k, j in zip(labels, order, strict=True))
    letter = labels[order.index(correct)]
    choices = {"all": [s.encode(k)[0] for k in labels], "positive": s.encode(letter)}
    return s.qa(
        i,
        family,
        q,
        letter,
        tag=tag,
        verified=True,
        choice=choices,
        semantic=semantic or stem,
        anchors=anchors,
    )


def science(s, i, r):
    q = r["messages"][0]["content"]
    v = r["messages"][-1].get("content") or ""
    last = v.strip().splitlines()[-1] if v.strip() else ""
    ans = re.search(r"(?:^|[\W_])([A-J])[\s\W_]{0,12}$", last)
    if not ans:
        return s.reject("mcq_key")
    items = re.split(r"\n([A-J])\)\s*", q)
    if len(items) < 9 or items[1::2] != list("ABCDEFGHIJ"[: len(items) // 2]):
        return s.reject("mcq_layout")
    stem = items[0].strip()
    if "\n\n" in stem and re.search(r"format|exact|choice|option", stem.split("\n\n")[0], re.I):
        stem = stem.split("\n\n", 1)[1].strip()
    opts = [t.split("\n\n")[0].strip() for t in items[2::2]]
    if ans[1] not in items[1::2] or re.search(
        r"all of|none of|both [A-J]\b|[A-J] and [A-J]\b|option [A-J]\b|in this exact format",
        stem + " " + " ".join(opts),
        re.I,
    ):
        return s.reject("order_dependence")
    return choice(
        s,
        i,
        "sci:" + str(r["metadata"].get("subtopic") or digest(stem)),
        stem,
        opts,
        ord(ans[1]) - 65,
        "science_mcq",
    )


def english(text):
    return sum(c.isascii() for c in text[:2000]) >= 0.93 * len(text[:2000])


def web(s, i, r):
    doc = r["text"].strip()
    if not english(doc) or len(doc) < 850 or len(doc) > 42000:
        return False
    if s.name == "fw" and (r["int_score"] < 4 or r["language"] != "en"):
        return False
    host = (urlsplit(r["url"]).hostname or "").removeprefix("www.")
    if not host or re.search(
        r"quora|brainly|chegg|coursehero|quizlet|artofproblemsolving|stackexchange|examanswers",
        host,
    ):
        return s.reject("excluded_web_host")
    if re.search(r"(?i)answer key|test bank|\b(?:MATH-500|GSM8K|MMLU|arc_challenge)\b", doc):
        return False
    if len(doc) > 8100:
        cuts = [m.end() for m in re.finditer(r"[.!?]\s*\n+", doc[:8100])]
        if not cuts or cuts[-1] < 1700:
            return False
        doc = doc[: cuts[-1]].strip()
    if s.name == "fm":
        if not re.search(r"[=∑∫√]|\\frac|equation|theorem", doc):
            return False
        units = [u.strip() for u in re.split(r"\n\s*\n", doc) if u.strip()]
        if len(units) < 2:
            units = re.split(r"(?<=[.!?])\s+", doc)
        if len(units) < 2:
            return False
        idx = max(1, len(units) // 3)
        p = "\n\n".join(units[:idx])
        a = "\n\n".join(units[idx:])
        if min(len(p), len(a)) < 120:
            return False
        return s.qa(
            i,
            host,
            p,
            a,
            raw=(p, "\n\n" + a),
            tag="math_continuation",
            extra={"url_hash": digest(r["url"])},
        )
    # Cloze in source context with a verifiable original term.
    words = re.findall(r"\b[a-z]{6,}\b", doc)
    counts = {}
    for w in words:
        if w not in STOP:
            counts[w] = counts.get(w, 0) + 1
    suitable = sorted(w for w, c in counts.items() if c >= 2)
    if len(suitable) < 4:
        return False
    options = random.Random(i + 717).sample(suitable, 4)
    key = options[0]
    start = list(re.finditer(r"\b" + key + r"\b", doc))[-1].start()
    stem = (
        "Which term restores the original passage?\n"
        + doc[:start]
        + "[blank]"
        + doc[start + len(key) :]
    )
    return choice(s, i, host, stem, options, 0, "grounded_cloze", semantic=doc[:550])


def factual(s, i, r):
    text = r["claim"]
    evidence = r["evidence"]
    if not evidence or not all(len(t) >= 3 and t[2] for t in evidence):
        return False
    lines = [f"{t[0].replace('_', ' ')} — {t[2]}" for t in evidence]
    opts = ["Supported", "Refuted", "Insufficient information"]
    key = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"].index(r["label"])
    q = (
        "Judge the statement using only these excerpts.\n"
        + "\n".join(lines)
        + "\nStatement: "
        + text
    )
    return choice(
        s,
        i,
        "fever:" + evidence[0][0],
        q,
        opts,
        key,
        "fact_" + str(key),
        semantic=text,
        anchors=["wiki:" + str(t[0]).lower().replace("_", " ") for t in evidence],
    )


def factual_sets(s):
    """Separate supported and refuted conclusions on a shared source page."""
    from collections import defaultdict

    bank = defaultdict(lambda: {"SUPPORTS": [], "REFUTES": []})
    different = None
    for i, r in enumerate(source(s.root, "fever")):
        if s.stats["tokens"] >= 3_700_000:
            break
        evidence = r["evidence"]
        if not evidence or not all(len(t) >= 3 and t[2] for t in evidence):
            continue
        page = evidence[0][0]
        factual(s, i, r)
        if i % 6 == 0 and different is not None:
            # A deliberately unrelated paragraph gives "insufficient", never "false".
            par = different["evidence"]
            if page != par[0][0] and not terms(r["claim"]) & terms(" ".join(t[2] for t in par)):
                unknown = {**r, "label": "NOT ENOUGH INFO", "evidence": par}
                pre = "Judge the statement using only these excerpts.\n"
                q = (
                    pre
                    + "\n".join(f"{v[0]} — {v[2]}" for v in par)
                    + "\nStatement: "
                    + unknown["claim"]
                )
                choice(
                    s,
                    i + 1000000,
                    "fever:" + page,
                    q,
                    ["Supported", "Refuted", "Insufficient information"],
                    2,
                    "missing_evidence",
                    semantic=r["claim"],
                    anchors=[
                        "wiki:" + p.lower().replace("_", " ") for p in [page, *(x[0] for x in par)]
                    ],
                )
        different = r
        group = bank[page]
        if r["label"] not in group:
            continue
        group[r["label"]].append(r)
        if min(map(len, group.values())) < 2:
            continue
        docs = [group[label].pop() for label in ("SUPPORTS", "REFUTES") for _ in range(2)]
        if len({v["claim"] for v in docs}) != 4:
            continue
        rng = random.Random(i + 189)
        rng.shuffle(docs)
        all_evidence = sorted({(t[0], t[2]) for v in docs for t in v["evidence"]})
        rng.shuffle(all_evidence)
        labels = list("ABCD")
        q = (
            "Two conclusions follow from these excerpts. "
            "Return the letter of either supported conclusion.\n"
        )
        q += "\n".join(
            f"{title.replace('_', ' ')} — {sentence}" for title, sentence in all_evidence
        )
        q += "\n" + "\n".join(f"{a}. {d['claim']}" for a, d in zip(labels, docs, strict=True))
        pos = [left for left, d in zip(labels, docs, strict=True) if d["label"] == "SUPPORTS"]
        s.qa(
            f"multi-{i}",
            "fever:" + page,
            q,
            rng.choice(pos),
            tag="multiple_supported",
            verified=True,
            choice=dict(
                all=[s.encode(a)[0] for a in labels], positive=[s.encode(a)[0] for a in pos]
            ),
            semantic=" ".join(d["claim"] for d in docs),
            anchors=["wiki:" + a.lower().replace("_", " ") for a, _ in all_evidence],
        )


def role_pairs(s, i, r):
    """Counterfactual pairs with explicit owner roles and equal-length options."""
    people = (
        "Alma",
        "Rosa",
        "Mira",
        "Leah",
        "Jane",
        "Lina",
        "Joan",
        "Nina",
        "Iris",
        "Lena",
        "Hugo",
        "Leon",
        "Ivan",
        "John",
        "Sean",
        "Noah",
        "Theo",
        "Alex",
        "Kai",
        "Max",
    )
    words = re.findall(r"\b[a-z]{5,10}\b", r["text"])
    objects = {
        "ticket",
        "pencil",
        "jacket",
        "basket",
        "vase",
        "puzzle",
        "compass",
        "mirror",
        "letter",
        "medal",
        "notebook",
        "painting",
        "camera",
        "keychain",
        "flower",
        "hammer",
        "coin",
        "shell",
        "scarf",
        "poster",
        "button",
        "necklace",
        "guitar",
        "violin",
        "watch",
        "pillow",
        "bottle",
        "stone",
        "purse",
        "bracelet",
        "pocket",
        "clock",
        "brush",
        "trophy",
        "balloon",
        "book",
        "rabbit",
    }
    nouns = sorted(objects.intersection(words))
    if not nouns:
        return
    rng = random.Random(4519 + i)
    # Both orders are generated from a single source. The object only supplies vocabulary.
    names = rng.sample(people[:18], 2)
    noun = rng.choice(nouns)
    mode = rng.randrange(4)
    for j, (a, b) in enumerate([names, names[::-1]]):
        stem, who = [
            (f"{a} loaned a {noun} to {b}. They thanked the lender. Who borrowed it?", b),
            (f"{a} borrowed a {noun} from {b}. Later they gave it back. Who received it back?", b),
            (
                f"{a} lent their {noun} to {b}. When the loan ended, "
                "it was returned to its owner. Who owns it?",
                a,
            ),
            (f"{a} returned a borrowed {noun} to {b}. Who had been using it on loan?", a),
        ][mode]
        choice(
            s,
            1000000 + i * 2 + j,
            digest(r["prompt"]),
            stem,
            names,
            names.index(who),
            "role_pair",
            anchors=[f"role-story-{noun}-{mode}"],
        )


def story(s, i, r):
    text = r["text"].strip()
    if len(text) < 1050 or len(text) > 9300 or not english(text):
        return False
    sentences = [a.strip() for a in re.split(r"(?<=[.!?])\s+", text) if a.strip()]
    if len(sentences) < 10:
        return False
    candidates = [j for j, v in enumerate(sentences) if 50 < len(v) < 220]
    pos = next(
        (v for v in candidates if v > len(sentences) * 0.48 and v < len(sentences) - 2), None
    )
    if not pos:
        return False
    q = "Which sentence best fills the gap in this story?\n" + " ".join(sentences[:pos])
    q += " [missing] " + " ".join(sentences[pos + 1 : pos + 3])
    rest = [v for v in candidates if v >= pos + 3]
    if len(rest) < 2:
        return False
    vals = [sentences[pos]] + [
        sentences[v]
        for v in sorted(rest, key=lambda v: abs(len(sentences[v]) - len(sentences[pos])))[:2]
    ]
    return choice(
        s, i, digest(r["prompt"]), q, vals, 0, "story", semantic=sentences[0] + " " + sentences[1]
    )


def musique(s, i, r):
    supports = [p for p in r["paragraphs"] if p["is_supporting"]]
    others = [p for p in r["paragraphs"] if not p["is_supporting"]]
    take = [p for p in supports]
    for p in others:
        if sum(len(t["paragraph_text"]) for t in take) + len(p["paragraph_text"]) < 8000:
            take.append(p)
    if not take:
        return False
    random.Random(i).shuffle(take)
    docs = "\n".join(f"[{p['idx']}] {p['title']} — {p['paragraph_text']}" for p in take)
    question = r["question"]
    q = (
        "Use only the numbered passages. Cite supporting passage numbers. "
        "If evidence is incomplete, say so.\n"
    )
    q += docs + "\n" + question
    if r["answerable"]:
        if not supports or not any(
            str(t).lower() in docs.lower() for t in [r["answer"], *(r["answer_aliases"] or [])] if t
        ):
            return s.reject("missing_support")
        a = r["answer"] + " " + " ".join(f"[{p['idx']}]" for p in supports)
    else:
        a = "Insufficient information."
    anchors = ["subq:" + str(t["id"]) for t in r["question_decomposition"]]
    anchors.extend("wiki:" + p["title"].lower().replace("_", " ") for p in supports)
    return s.qa(
        i,
        question,
        q,
        a,
        tag="multi_hop" if r["answerable"] else "incomplete",
        verified=True,
        semantic=question,
        anchors=anchors,
    )


def terms(text):
    return set(re.findall("[a-z]{4,}", text.lower())) - STOP


def citation(s, i, r):
    q, a = r["prompt"], r["response"]
    if (
        not english(q)
        or "[Document End]" not in q
        or "[Document Start]" not in q
        or q.count(" the ") <= 15
    ):
        return False
    pre, document = q.split("[Document Start]", 1)
    body, ask = document.rsplit("[Document End]", 1)
    doc = {int(m[1]): m[2] for m in re.finditer(r"<C(\d+)>(.*?)(?=<C\d+>|\Z)", body, re.S)}
    if not doc or len(ask) > 1600 or not ask.strip():
        return False
    relevant = set()
    for statement, refs in re.findall(r"<statement>(.*?)<cite>(.*?)</cite>", a, re.S):
        part = set()
        for left, h in re.findall(r"\[(\d+)-(\d+)\]", refs):
            if int(h) > max(doc) or int(left) > int(h):
                return False
            part.update(range(int(left), int(h) + 1))
        if not part:
            continue
        if not part.issubset(doc):
            return False
        words = terms(statement)
        if len(words) >= 4 and not words.intersection(terms(" ".join(doc[v] for v in part))):
            return s.reject("citation_lexical")
        relevant.update(part)
    if not relevant or not a.rstrip().endswith("</statement>"):
        return False
    # Keep references intact. Remove only whole unreferenced chunks, retaining original IDs.
    indices = sorted(doc, key=lambda j: (j not in relevant, min(abs(j - v) for v in relevant), j))
    fixed = pre + "[Document Start]\n[Document End]\n" + ask.strip()
    lengths = [
        len(t.ids)
        for t in s.tok.encode_batch(
            ["<C" + str(j) + ">" + doc[j] for j in indices], add_special_tokens=False
        )
    ]
    base = len(s.encode(fixed)) + len(s.encode(a)) + 20
    available = base + sum(lengths)
    target = next((n for n in (32768, 16384, 8192) if n * 0.97 < available), 0)
    if not target:
        return False
    selected = []
    for j, cost in zip(indices, lengths, strict=True):
        if base + cost <= target - 32:
            selected.append(j)
            base += cost
    if not relevant.issubset(selected) or base < target * 0.96:
        return False
    text = (
        pre + "[Document Start]\n" + "".join("<C" + str(j) + ">" + doc[j] for j in sorted(selected))
    )
    text += "\n[Document End]\n" + ask.strip()
    return s.qa(
        i,
        digest(body),
        text,
        a,
        limit=target,
        semantic=ask.strip(),
        tag="citations",
        extra=dict(target=target, first_ref=min(relevant), evidence=len(relevant)),
    )


def curate(s):
    key = s.name
    if key == "fever":
        return factual_sets(s)
    thresholds = {
        "sci": 5500000,
        "fw": 5500000,
        "fm": 3000000,
        "fever": 3000000,
        "cosmo": 2800000,
        "mq": 3200000,
        "nm4": 4200000,
    }
    fn = {
        "sci": science,
        "fw": web,
        "fm": web,
        "fever": factual,
        "cosmo": story,
        "mq": musique,
        "cite": citation,
        "nm4": use_math,
    }[key]
    for i, r in enumerate(source(s.root, key)):
        if key == "cosmo":
            role_pairs(s, i, r)
        fn(s, i, r)
        if s.stats["tokens"] > thresholds.get(key, 100000000):
            break
