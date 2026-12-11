import hmac
import json
from functools import lru_cache
from pathlib import Path

from fastapi import Header, HTTPException

from app import config


@lru_cache
def _users() -> dict:
    return json.loads((Path(config.DATA_DIR) / "users.json").read_text())


def get_user(x_api_key: str | None = Header(default=None)) -> dict:
    if x_api_key:
        for key, user in _users().items():
            if hmac.compare_digest(key, x_api_key):
                return user
    raise HTTPException(status_code=401, detail="Invalid or missing API key")


def require_admin(user: dict) -> None:
    if "admin" not in user["groups"]:
        raise HTTPException(status_code=403, detail="Admin only")