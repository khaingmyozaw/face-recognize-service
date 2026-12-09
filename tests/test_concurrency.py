"""Inference is not serialized by a process-wide lock."""

from __future__ import annotations

import asyncio

import httpx
from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS, FakeFaceEngine


def test_concurrent_embed_requests_overlap(
    client: TestClient, fake_engine: FakeFaceEngine, jpeg_bytes: bytes
) -> None:
    fake_engine.analyze_delay_s = 0.05

    async def _run() -> None:
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:

            async def once() -> httpx.Response:
                return await http.post(
                    "/v1/embed",
                    headers=AUTH_HEADERS,
                    files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
                )

            left, right = await asyncio.gather(once(), once())
            assert left.status_code == 200, left.text
            assert right.status_code == 200, right.text

    asyncio.run(_run())
    assert fake_engine.max_in_flight >= 2
