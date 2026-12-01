"""Writes the site's data files (site/data/*.json)."""
import json
import math
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import config


def _val(v):
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isnan(v) or math.isinf(v):
            return None
        return int(v) if v.is_integer() and abs(v) < 1e15 else round(v, 4)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (datetime, pd.Timestamp)):
        return v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    return v


def table(df):
    """A DataFrame as {"cols": [...], "rows": [[...], ...]} (much smaller than a list of objects)."""
    if df is None or not len(df.columns):
        return {"cols": [], "rows": []}
    return {"cols": [str(c) for c in df.columns],
            "rows": [[_val(v) for v in row] for row in df.itertuples(index=False, name=None)]}


def write(name, obj):
    config.DATA.mkdir(parents=True, exist_ok=True)
    path = config.DATA / name
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return len(text)
