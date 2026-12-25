"""The cluster router and a namespace owner that dies in the middle of a
streamed response: the client must see a broken response, not a short one."""
import asyncio
import logging

import httpx
import pytest

pytest.importorskip("uvicorn")

from memd.metrics import METRICS  # noqa: E402
from memd.server.cluster import ClusterConfig, ClusterMiddleware, Decision  # noqa: E402

LINE = b'{"id":"r1"}\n'


async def _through_router(abort: bool):
    """GET an export through a router whose owner sends one chunk, then
    drops the connection (or ends the stream)."""
    import uvicorn
    from starlette.applications import Starlette

    async def owner(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/x-ndjson\r\n"
                     b"transfer-encoding: chunked\r\n\r\n")
        writer.write(b"%x\r\n%s\r\n" % (len(LINE), LINE))
        await writer.drain()
        await asyncio.sleep(0.1)
        if abort:
            writer.transport.abort()
        else:
            writer.write(b"0\r\n\r\n")
            await writer.drain()
            writer.close()

    upstream = await asyncio.start_server(owner, "127.0.0.1", 0)
    port = upstream.sockets[0].getsockname()[1]

    class Router:
        registry = None

        def resolve(self, ns, exclude):
            return Decision("proxy", "n2", f"http://127.0.0.1:{port}")

        def still_serving(self, *a):
            return True

        def forget(self, ns):
            pass

    # inside a real app: its error middleware is around the router
    app = Starlette()
    app.add_middleware(ClusterMiddleware, router=Router(),
                       cfg=ClusterConfig("n1", "http://127.0.0.1:1", "x" * 16))
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None, lifespan="off"))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.02)
        at = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(timeout=10) as c:
            return await c.get(f"http://127.0.0.1:{at}/v1/ns/a/export")
    finally:
        server.should_exit = True
        await task
        upstream.close()


def test_an_owner_that_dies_mid_stream_breaks_the_client_response(caplog):
    with caplog.at_level(logging.WARNING, logger="memd.cluster"):
        with pytest.raises(httpx.RemoteProtocolError):
            asyncio.run(_through_router(abort=True))
    assert "memd_router_truncated_responses_total" in METRICS.render_prometheus()
    assert any("mid-response" in r.getMessage() for r in caplog.records)


def test_a_complete_stream_passes_through():
    r = asyncio.run(_through_router(abort=False))
    assert r.status_code == 200 and r.content == LINE
