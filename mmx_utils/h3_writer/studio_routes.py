"""Routes of the media tools, Sequence and Music 3 (ours). Contract: API_writer_media.md. routes.add_routes calls add(); its
checks (this machine, this page, JSON only) guard every route here too."""

from __future__ import annotations

from typing import Any, Callable

from . import capture as C
from . import edit_videos, media_tools, music, sequence, sequence_store
from .host import Host
from .problems import Problem


def _whole(query: Any, key: str, least: int, most: int, default: int | None) -> int | None:
    text = query.get(key) or ""
    if not text:
        return default
    if not (text.isascii() and text.isdigit() and len(text) < 10 and least <= int(text) <= most):
        raise Problem("bad_request", f"{key} must be a whole number from {least} to {most}.", key)
    return int(text)


def do_view(query: dict, host: Host) -> tuple[bytes, str, dict]:
    f = media_tools.pick({k: query.get(k, "") for k in ("kind", "name", "subfolder", "type")}, host, ("image", "video"))
    seconds = None
    if query.get("seconds"):
        try:
            seconds = edit_videos.finite(float(query["seconds"]), "seconds")
        except ValueError:
            raise Problem("bad_request", "seconds must be a number, 0 or more.", "seconds") from None
    return media_tools.view(f, _whole(query, "frame", 0, 10 ** 8, None), seconds, _whole(query, "side", 64, 4096, 1536))


def do_sequences() -> dict:
    return {"sequences": sequence_store.listed(), "instructions": sequence.defaults(), "limits": sequence.LIMITS}


def add(route: Callable, off: Callable, read_body: Callable, host: Host) -> None:
    from aiohttp import web

    def picture(data: bytes, mime: str, headers: dict | None = None) -> Any:
        return web.Response(body=data, content_type=mime, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                                                   **(headers or {})})

    def post(call: Callable) -> Callable:               # call(body, host), off the event loop
        async def handler(request):
            return await off(call, await read_body(request), host)
        return handler

    def number(request: Any, key: str) -> int:
        n = request.match_info[key]
        return int(n) if n.isascii() and n.isdigit() and len(n) < 4 else -1

    async def view(request):
        return picture(*await off(do_view, dict(request.query), host))

    async def job(request):
        return media_tools.get(request.match_info["id"]).view()

    async def cancel(request):
        found = media_tools.get(request.match_info["id"])
        await read_body(request)
        return media_tools.cancel(found)

    async def sees(request):
        return await off(media_tools.sees, C.get(request.match_info["id"]), number(request, "n"), host)

    async def seen(request):
        cap = C.get(request.match_info["id"])
        return picture(await off(media_tools.seen_frame, cap, number(request, "n"), number(request, "k")), "image/png")

    async def sequences(request):
        return await off(do_sequences)

    async def sequence_get(request):
        sid = request.match_info["id"]
        return await off(lambda: sequence.show(sequence_store.load(sid), host))

    async def sequence_write(request):
        return await off(sequence.write, request.match_info["id"], await read_body(request), host)

    async def sequence_remove(request):
        await read_body(request)
        return await off(sequence.remove, request.match_info["id"], host)

    async def music_get(request):
        return await off(music.describe, host)

    for method, path, call in (
            ("post", "/media/info", post(lambda body, h: media_tools.facts(media_tools.pick(body.get("file"), h)))),
            ("get", "/media/view", view), ("post", "/media/make", post(media_tools.make)), ("get", "/media/job/{id}", job),
            ("post", "/media/job/{id}/cancel", cancel), ("get", "/capture/{id}/sees/{n}", sees),
            ("get", "/capture/{id}/sees/{n}/{k}", seen), ("get", "/sequences", sequences),
            ("post", "/sequence/save", post(sequence.save)), ("get", "/sequence/{id}", sequence_get),
            ("post", "/sequence/{id}/write", sequence_write), ("post", "/sequence/{id}/remove", sequence_remove),
            ("get", "/music", music_get), ("post", "/music/check", post(lambda body, h: music.check(body))),
            ("post", "/music/write", post(music.write))):
        route(method, path, call)
