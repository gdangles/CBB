"""Small client for the CollegeBasketballData.com API."""
import hashlib
import json
import os
import time

import requests

from . import config

session = requests.Session()
CALLS = 0          # calls actually sent to the API this run
CACHED = 0         # answers reused from today's cache

# Same-day cache: the first run of the day saves every answer here; later runs that day
# (code changes, reruns) reuse them instead of spending API calls. The GitHub workflow keeps
# this folder between runs. Set CBB_FRESH=1 to skip it and pull everything again.
CACHE_DIR = config.ROOT / ".api_cache"


def _cache_file(endpoint, params):
    key = json.dumps([endpoint, sorted(params.items())], default=str)
    return CACHE_DIR / config.today_et().isoformat() / (hashlib.sha1(key.encode()).hexdigest() + ".json")


class ApiError(RuntimeError):
    pass


def get(endpoint, **params):
    """GET an endpoint and return parsed JSON (drops None params). Retries brief outages."""
    global CACHED
    if not config.API_KEY:
        raise ApiError("No API key. Set the CBBD_API_KEY environment variable "
                       "(in GitHub: Settings > Secrets and variables > Actions).")
    params = {k: v for k, v in params.items() if v is not None}
    cache = _cache_file(endpoint, params)
    if cache.exists() and os.environ.get("CBB_FRESH") != "1":
        CACHED += 1
        return json.loads(cache.read_text())
    data = _fetch(endpoint, params)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def _fetch(endpoint, params):
    global CALLS
    headers = {"Authorization": f"Bearer {config.API_KEY}", "Accept": "application/json"}
    for attempt in range(3):
        CALLS += 1
        try:
            resp = session.get(f"{config.BASE_URL}{endpoint}", params=params, headers=headers, timeout=90)
        except requests.RequestException as e:
            if attempt == 2:
                raise ApiError(f"{endpoint}: {e}") from e
            time.sleep(10 * (attempt + 1))
            continue
        if resp.status_code == 401:
            raise ApiError("401 Unauthorized - check the CBBD_API_KEY secret.")
        if resp.status_code == 429:
            raise ApiError("429 Too Many Requests - the monthly or rate limit was hit.")
        if resp.status_code >= 500 and attempt < 2:
            time.sleep(10 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise ApiError(f"{endpoint}: no response")
