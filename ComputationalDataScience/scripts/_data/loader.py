"""
STAT 418 · shared loader for the real tabular datasets used in Chapters 3-5.

Mirrors the Chapter 6 corpus loader's contract: the datasets are hosted on the course
Supabase bucket and fetched on demand (cached locally), so students can run the scripts
WITHOUT the instructor's repo checkout. Every Ch3-5 script pulls identical data with one
call, so provenance and any NA / cutoff policy lives in one place (see BDA/DATA_CARD.md).

    from _data.loader import load_morley, load_freethrows, ft_cumulative
    morley = load_morley()                      # Michelson speed-of-light (km/s - 299000)
    games  = load_freethrows("Stephen Curry")   # game-by-game FT log, 2023-24
    k, n   = ft_cumulative("Stephen Curry", min_attempts=30)   # first >=30 FTA: (34, 36)
"""
from __future__ import annotations

import csv
import os
import urllib.request

# Datasets live on the course Supabase bucket, organized by chapter (matching
# Data/Chapter6 for the Ch6 corpus). The Chapter 5 sets (Michelson + NBA free throws)
# live in Data/Chapter5. (When Ch3/Ch4 add data, give load_bda a chapter argument.)
SUPABASE_BASE = ("https://pqyjaywwccbnqpwgeiuv.supabase.co/storage/v1/object/public/"
                 "STAT%20418%20Images/Data/")  # append Chapter{N}/<name>
# repo-root BDA/ resolved relative to this file (scripts/_data/loader.py -> ../../BDA)
_BDA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "BDA"))
# download cache used only when the repo's BDA/ is absent (i.e. on a student's machine)
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_bda_cache")


def load_bda(name: str, chapter: int = 5) -> list[dict]:
    """Return a BDA dataset CSV as a list of row dicts.

    Resolution order: (1) the repo's BDA/<name> if present (instructor checkout);
    (2) a local download cache; (3) download from the course Supabase bucket and cache
    it. Students without the repo's BDA/ folder get the file fetched automatically on
    the first run -- the same contract as the Chapter 6 corpus loader.

    `chapter` selects the Supabase Data/Chapter{N}/ folder (default 5; Ch4 data such as
    Advertising.csv lives in Data/Chapter4/). The repo BDA/ folder is flat, so the
    chapter only affects the Supabase download path used on a student's machine.
    """
    local = os.path.join(_BDA, name)
    if os.path.exists(local):
        path = local
    else:
        path = os.path.join(_CACHE, name)
        if not os.path.exists(path):
            os.makedirs(_CACHE, exist_ok=True)
            url = f"{SUPABASE_BASE}Chapter{chapter}/{name}"
            print(f"Downloading {name} from Supabase -> {path}")
            urllib.request.urlretrieve(url, path)
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_morley(chapter: int = 5) -> list[dict]:
    """Michelson's 1879 speed-of-light runs. `Speed` is km/s minus 299000
    (so 850 -> 299850); `Expt` 1-5, `Run` 1-20. n = 100.

    `chapter` selects the Supabase Data/Chapter{N}/ folder for students without the
    repo. morley.csv is mirrored in both Chapter4 (Ch4 bootstrap thread) and
    Chapter5 (Normal thread); default 5 keeps existing Ch5 behavior."""
    rows = load_bda("morley.csv", chapter=chapter)
    for r in rows:
        r["Expt"], r["Run"], r["Speed"] = int(r["Expt"]), int(r["Run"]), int(r["Speed"])
    return rows


def load_titanic(chapter: int = 5, filename: str = "Titanic-Dataset.csv") -> list[dict]:
    """Kaggle Titanic passenger data (891 rows). Key columns: Survived (0/1),
    Pclass (1-3), Sex, Age (177 blank). The §5.6 logistic example fits
    Survived ~ Sex + Pclass + Age on the 714 complete-Age cases. See BDA/DATA_CARD.md.

    `chapter`/`filename` select the Supabase copy for students without the repo: Ch5
    uses Titanic-Dataset.csv in Data/Chapter5; the Ch4 bootstrap-SE example uses the
    byte-identical titanic.csv in Data/Chapter4 (default 5 keeps Ch5 behavior)."""
    return load_bda(filename, chapter=chapter)


def load_law_school(chapter: int = 4) -> list[dict]:
    """Efron-Tibshirani law-school data: the classic n = 15 sample of (LSAT, GPA)
    pairs for U.S. law schools (a random subset of the 82-school population), used in
    Efron & Tibshirani (1993). This is the dataset they use to motivate BCa; in the deck
    it anchors the correlation-CI boundary lesson (Slides 34/38). Lives in Data/Chapter4."""
    rows = load_bda("law_school.csv", chapter=chapter)
    for r in rows:
        r["LSAT"], r["GPA"] = float(r["LSAT"]), float(r["GPA"])
    return rows


def load_freethrows(player: str | None = None, chapter: int = 5) -> list[dict]:
    """2023-24 game-by-game free-throw log (cumulative columns included). Pass a
    player name to filter (e.g. 'Stephen Curry'); otherwise return all four.

    `chapter` selects the Supabase Data/Chapter{N}/ copy (default 5 = Ch5 thread; the
    Ch3 binomial-CI example passes chapter=3)."""
    rows = load_bda("nba_freethrows_2023_24.csv", chapter=chapter)
    for r in rows:
        for k in ("game", "ft", "fta", "cum_ft", "cum_fta"):
            r[k] = int(r[k])
        r["cum_rate"] = float(r["cum_rate"]) if r["cum_rate"] else None
    return [r for r in rows if r["player"] == player] if player else rows


def load_freethrow_career() -> dict:
    """Career FT totals keyed by player: {player: {'ft', 'fta', 'pct', 'role'}}."""
    out = {}
    for r in load_bda("nba_freethrow_career.csv"):
        out[r["player"]] = {"ft": int(r["career_ft"]), "fta": int(r["career_fta"]),
                            "pct": float(r["career_ft_pct"]), "role": r["role"]}
    return out


def ft_cumulative(player: str, min_attempts: int | None = None,
                  through_date: str | None = None) -> tuple[int, int]:
    """Cumulative (makes, attempts) for a player's 2023-24 free throws.

    With no cutoff -> full-season total. `min_attempts` -> the first game by which
    cumulative FTA reaches that many (the documented early-season cutoff for the
    n-slider). `through_date` (YYYY-MM-DD) -> cumulative through that date.
    """
    games = load_freethrows(player)
    if not games:
        raise ValueError(f"no free-throw data for {player!r}")
    if min_attempts is not None:
        for g in games:
            if g["cum_fta"] >= min_attempts:
                return g["cum_ft"], g["cum_fta"]
    if through_date is not None:
        elig = [g for g in games if g["date"] <= through_date]
        if elig:
            return elig[-1]["cum_ft"], elig[-1]["cum_fta"]
    last = games[-1]
    return last["cum_ft"], last["cum_fta"]


def main() -> None:
    # Quick self-check / demo of the loader.
    morley = load_morley()
    mean = sum(r["Speed"] for r in morley) / len(morley)
    print(f"morley: n={len(morley)}, mean Speed={mean:.1f} -> {299000 + mean:.1f} km/s "
          f"(true 299792.458)")

    career = load_freethrow_career()
    for player, c in career.items():
        print(f"  {player:18s} career FT {c['ft']}/{c['fta']} = {c['pct']:.3f}")

    # The Curry n-slider endpoints used on the slides.
    k_early, n_early = ft_cumulative("Stephen Curry", min_attempts=30)
    k_full, n_full = ft_cumulative("Stephen Curry")
    print(f"  Curry early (first >=30 FTA): {k_early}/{n_early} = {k_early / n_early:.3f}")
    print(f"  Curry full season:           {k_full}/{n_full} = {k_full / n_full:.3f}")


if __name__ == "__main__":
    main()
