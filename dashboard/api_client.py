"""The dashboard's only way to reach data: the TicketIQ HTTP API."""

import os

import httpx

BASE_URL = os.getenv("TICKETIQ_API_URL", "http://127.0.0.1:8000")


class ApiError(RuntimeError):
    """A message that is safe to show to the user."""


def request(method: str, path: str, **kwargs):
    try:
        response = httpx.request(method, BASE_URL + path, timeout=60, **kwargs)
    except httpx.HTTPError as error:
        raise ApiError(
            f"Cannot reach the API at {BASE_URL}. Start it, then reload this page."
        ) from error
    if response.is_error:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text[:200]
        raise ApiError(f"The API answered {response.status_code}: {detail}")
    return response.json()
