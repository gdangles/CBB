"""How far the road team travels: miles between the two schools (pipeline/team_locations.csv)."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def locations():
    df = pd.read_csv(Path(__file__).with_name("team_locations.csv"))
    return {r.team: (r.lat, r.lon) for r in df.itertuples()}


def miles(away, home, neutral=False):
    """Miles from the road team's school to the home team's. None for neutral sites or unknown schools."""
    loc = locations()
    if neutral or away not in loc or home not in loc:
        return None
    la, lo, la2, lo2 = np.radians([*loc[away], *loc[home]])
    h = np.sin((la2 - la) / 2) ** 2 + np.cos(la) * np.cos(la2) * np.sin((lo2 - lo) / 2) ** 2
    return float(3959 * 2 * np.arcsin(np.sqrt(h)))
