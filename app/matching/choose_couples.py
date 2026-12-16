"""Step 6: choose the couples from all the scored pairs.

1. Leave out anyone the rules exclude (matching/rules.py): not an adult, a
   repeat of someone already counted, or a pair blocked as same apparent gender.
2. Keep only pairs scoring at least MIN_MATCH_SCORE (35).
3. JOINT CHOICE, not just "take the top pair": the set of pairs where nobody is
   used twice and the total of (score - 35) is as high as possible wins. This
   is a MAXIMUM-WEIGHT MATCHING, solved exactly by BITMASK DYNAMIC PROGRAMMING:
   for the first unpaired person, try "leave them single" and "pair them with
   each remaining person", remember (cache) the best answer for every set of
   remaining people, and keep the best total. Subtracting 35 means a strong pair
   is never broken up just to make two weak ones.
   Above MAX_JOINT_PEOPLE (16) adults it would be too slow, so a GREEDY choice
   is used instead: best pair first, then the best pair among those left, etc.
4. Give every person a status: paired, not paired (and why), excluded (and why).

TARGETED MODE: the user can pick one or more people ("find a match for Person
C"). Then only pairs that include a chosen person are considered, the same joint
choice picks the best partner for each of them (nobody used twice), and each
chosen person also gets their top options, best first.

Match levels: Strong 75+, Good 60-74, Possible 50-59, Weak 35-49.
"""

from __future__ import annotations

from functools import lru_cache

from app import config
from app.matching.pair_score import match_level
from app.matching.rules import exclusion_reason, is_eligible

# Lowered from 50 to 35 once the apparent-gender rule removed the main source of
# false matches (same-age friends or siblings of the same gender).
MIN_MATCH_SCORE = 35
MAX_JOINT_PEOPLE = 16   # exact joint search up to this many adults; greedy beyond


def _pair_entry(p: dict) -> dict:
    return {"pair": [p["a"], p["b"]], "match_score": p["match_score"],
            "level": match_level(p["match_score"]), "reasons": p["reasons"],
            "breakdown": p.get("breakdown", [])}


def people_status(people: dict[str, dict], excluded: list[dict], pairs: list[dict],
                  scored_pairs: list[dict], targets: list[str] | None = None) -> list[dict]:
    """One line per detected person: paired, excluded (and why), or not paired (and why)."""
    reasons = {e["label"]: e["reason"] for e in excluded}
    partner = {}
    for p in pairs:
        a, b = p["pair"]
        partner[a], partner[b] = (b, p["match_score"]), (a, p["match_score"])
    out = []
    for label in people:
        if label in partner:
            other, score = partner[label]
            out.append({"label": label, "status": "paired", "detail": f"Paired with {other} ({score}/100)"})
        elif people[label].get("duplicate_of"):
            keep = people[label]["duplicate_of"]
            out.append({"label": label, "status": "duplicate",
                        "detail": f"Same person as {keep}, so counted once"})
        elif targets and label not in targets and label not in reasons:
            out.append({"label": label, "status": "not_selected",
                        "detail": "Not selected: only matches for the chosen people are shown"})
        elif label in reasons:
            age = people[label].get("age") or {}
            extra = ""
            if age.get("confirmed_by_user"):
                extra = ""
            elif age.get("reason") == "face too small to check age" and "face_px" in age:
                extra = f" ({age['face_px']} px wide; needs {config.MIN_FACE_FOR_AGE})"
            elif age.get("reason") == "face too blurry to check age" and "sharpness" in age:
                extra = f" (sharpness {age['sharpness']}; needs {config.MIN_SHARPNESS_FOR_AGE})"
            out.append({"label": label, "status": "excluded", "detail": f"Not matched: {reasons[label]}{extra}"})
        else:
            options = [p for p in scored_pairs if label in (p["a"], p["b"])
                       and not ({p["a"], p["b"]} & set(reasons)) and not p.get("blocked")]
            if not options:
                detail = "Not paired: no other adult to pair with"
            else:
                best = max(options, key=lambda p: p["match_score"])
                other = best["b"] if best["a"] == label else best["a"]
                if best["match_score"] < MIN_MATCH_SCORE:
                    detail = (f"Not paired: best option {other} scored {best['match_score']}, "
                              f"below {MIN_MATCH_SCORE}")
                else:
                    detail = (f"Not paired: best option {other} ({best['match_score']}) "
                              "fits better with someone else")
            out.append({"label": label, "status": "unpaired", "detail": detail})
    return out


def best_matching(candidates: list[dict]) -> list[dict]:
    """Non-overlapping pairs with the highest total (score - MIN_MATCH_SCORE).

    Exact search over subsets of people (bitmask dynamic programming). Subtracting
    the threshold means a strong pair is never broken up just to make two weak ones.
    """
    people = sorted({p["a"] for p in candidates} | {p["b"] for p in candidates})
    if len(people) > MAX_JOINT_PEOPLE:          # very large groups: best-first, then improve it
        chosen, used = [], set()
        for p in candidates:                    # already sorted best-first
            if p["a"] not in used and p["b"] not in used:
                chosen.append(p)
                used.update((p["a"], p["b"]))
        return improve_by_swapping(chosen, candidates)
    index = {name: i for i, name in enumerate(people)}
    edges = {}
    for p in candidates:
        edges[(index[p["a"]], index[p["b"]])] = p

    @lru_cache(maxsize=None)
    def solve(free: int) -> tuple[float, tuple]:
        if free == 0:
            return 0.0, ()
        i = (free & -free).bit_length() - 1      # lowest free person
        rest = free & ~(1 << i)
        best = solve(rest)                       # option 1: leave person i unpaired
        for j in range(i + 1, len(people)):
            if rest & (1 << j):
                p = edges.get((i, j)) or edges.get((j, i))
                if p is not None:
                    value, picked = solve(rest & ~(1 << j))
                    value += p["match_score"] - MIN_MATCH_SCORE
                    if value > best[0]:
                        best = (value, picked + ((i, j),))
        return best

    _, picked = solve((1 << len(people)) - 1)
    return [edges.get((i, j)) or edges.get((j, i)) for i, j in picked]


def improve_by_swapping(chosen: list[dict], candidates: list[dict], max_rounds: int = 50) -> list[dict]:
    """Make a best-first choice better: for any two chosen couples A-B and C-D, try
    A-C + B-D and A-D + B-C, and keep a swap whenever it raises the total. Repeats
    until no swap helps. Used for groups too big for the exact search.
    """
    edge = {frozenset((p["a"], p["b"])): p for p in candidates}
    gain = lambda p: p["match_score"] - MIN_MATCH_SCORE
    chosen = list(chosen)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(chosen)):
            for j in range(i + 1, len(chosen)):
                a, b = chosen[i]["a"], chosen[i]["b"]
                c, d = chosen[j]["a"], chosen[j]["b"]
                now = gain(chosen[i]) + gain(chosen[j])
                for x, y in (((a, c), (b, d)), ((a, d), (b, c))):
                    p, q = edge.get(frozenset(x)), edge.get(frozenset(y))
                    if p and q and gain(p) + gain(q) > now + 1e-9:
                        chosen[i], chosen[j] = p, q
                        now, improved = gain(p) + gain(q), True
                        a, b, c, d = p["a"], p["b"], q["a"], q["b"]
        if not improved:
            break
    return chosen


def clean_targets(targets: list[str] | None, people: dict[str, dict]) -> list[str]:
    """Known labels only, in order, with a repeat of someone replaced by the person kept."""
    out = []
    for label in targets or []:
        if label in people:
            label = people[label].get("duplicate_of") or label
            if label not in out:
                out.append(label)
    return out


TOP_OPTIONS = 5


def predict(scored_pairs: list[dict], people: dict[str, dict], n_faces: int,
            targets: list[str] | None = None) -> dict:
    """Choose likely pairs jointly, never using a person twice.

    With ``targets``, only pairs that include at least one chosen person count.
    """
    targets = clean_targets(targets, people)
    excluded = [{"label": label, "reason": exclusion_reason(p)} for label, p in people.items() if not is_eligible(p)]
    out_labels = {e["label"] for e in excluded}
    ranked = sorted((p for p in scored_pairs if p["a"] not in out_labels and p["b"] not in out_labels
                     and not p.get("blocked")),
                    key=lambda p: (-p["match_score"], p["a"], p["b"]))
    pool = [p for p in ranked if not targets or p["a"] in targets or p["b"] in targets]

    chosen = best_matching([p for p in pool if p["match_score"] >= MIN_MATCH_SCORE])
    pairs = [_pair_entry(p) for p in sorted(chosen, key=lambda p: -p["match_score"])]

    result = {"pairs": pairs, "pair": None, "match_score": None, "level": None, "reasons": [],
              "excluded_people": excluded, "pairs_compared": len(scored_pairs),
              "people_status": people_status(people, excluded, pairs, scored_pairs, targets),
              "targets": targets}
    if targets:
        reasons = {e["label"]: e["reason"] for e in excluded}
        # The whole-group result, so the page can explain when a chosen person's own best
        # partner differs from the partner they get when everyone is matched together.
        group = best_matching([p for p in ranked if p["match_score"] >= MIN_MATCH_SCORE])
        group_partner = {}
        for p in group:
            group_partner[p["a"]], group_partner[p["b"]] = p["b"], p["a"]
        chosen_partner = {}
        for p in pairs:
            chosen_partner[p["pair"][0]], chosen_partner[p["pair"][1]] = p["pair"][1], p["pair"][0]
        result["target_options"] = [{
            "label": t,
            "group_partner": group_partner.get(t),
            "chosen_partner": chosen_partner.get(t),
            "excluded_reason": reasons.get(t),
            "options": [{"partner": p["b"] if p["a"] == t else p["a"], "match_score": p["match_score"],
                         "level": match_level(p["match_score"]), "below_cut_off": p["match_score"] < MIN_MATCH_SCORE,
                         "group_partner": group_partner.get(p["b"] if p["a"] == t else p["a"])}
                        for p in sorted((p for p in ranked if t in (p["a"], p["b"])),   # chosen partner first on a tie
                                        key=lambda p: (-p["match_score"], chosen_partner.get(t) not in (p["a"], p["b"])))
                        ][:TOP_OPTIONS],
        } for t in targets]
    if pairs:
        result.update({k: pairs[0][k] for k in ("pair", "match_score", "level", "reasons")})

    duplicates = sum(1 for p in people.values() if p.get("duplicate_of"))
    distinct = n_faces - duplicates
    excluded_real = len(excluded) - duplicates        # excluded for age, not as repeats
    eligible = len(people) - len(excluded)
    unreadable = sum(1 for e in excluded if e["reason"] in ("face too small to check age", "face too blurry to check age"))
    if duplicates:
        result["same_person_count"] = duplicates
    if distinct < 2:
        result["message"] = ("At least two people are needed to predict a pair."
                             + (" The photos show the same person." if duplicates else ""))
    elif eligible < 2 and unreadable and unreadable == excluded_real:
        result["message"] = ("The faces are too small for the app to tell adults from children. "
                             "Mark who is an adult under “Check ages” and press Find pairs.")
        result["needs_age_check"] = True
    elif eligible < 2:
        result["message"] = "Not enough adults to predict a pair. People who may be under 18 are never matched."
        if unreadable:
            result["message"] += " Some faces were too small to check: mark them under “Check ages”."
            result["needs_age_check"] = True
    elif targets and all(t in out_labels for t in targets):
        result["message"] = ("The chosen people can't be matched: "
                             + "; ".join(f"{t} ({next(e['reason'] for e in excluded if e['label'] == t)})" for t in targets) + ".")
    elif targets and not pairs:
        result["message"] = f"No likely match found for {', '.join(targets)}."
    elif not pairs:
        result["message"] = "No likely pair found in this photo."
    elif targets:
        names = [f"{p['pair'][0]} & {p['pair'][1]}" for p in pairs]
        result["message"] = f"Best match for {', '.join(targets)}: {', '.join(names)}."
    else:
        names = [f"{p['pair'][0]} & {p['pair'][1]}" for p in pairs]
        result["message"] = (f"{names[0]} are the most likely pair." if len(pairs) == 1
                             else f"{len(pairs)} likely pairs found: {', '.join(names)}.")
        if len(ranked) > 1 and ranked[1]["match_score"] == ranked[0]["match_score"] \
                and {ranked[1]["a"], ranked[1]["b"]} & set(pairs[0]["pair"]):
            result["tie"] = True
            result["message"] += " The top pair tied with another option, so it's a close call."
    return result
