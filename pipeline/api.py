"""Small client for the CollegeBasketballData.com API."""
import time

import requests

from . import config

session = requests.Session()
CALLS = 0


class ApiError(RuntimeError):
    pass


def get(endpoint, **params):
    """GET an endpoint and return parsed JSON (drops None params). Retries brief outages."""
    global CALLS
    if not config.API_KEY:
        raise ApiError("No API key. Set the CBBD_API_KEY environment variable "
                       "(in GitHub: Settings > Secrets and variables > Actions).")
    params = {k: v for k, v in params.items() if v is not None}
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
