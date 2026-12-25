"""Screen a 3D SDF query from PyMOL or ChimeraX."""

import json
import re
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_URL = "http://127.0.0.1:8765"


def _screen(query, top_k, url):
    body = json.dumps({
        "sdf": query.read_text(encoding="utf-8"),
        "top_k": int(top_k),
        "aligned_sdf": True,
    }).encode("utf-8")
    request = Request(url.rstrip("/") + "/screen", data=body,
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except HTTPError as exc:
        with exc:
            try:
                message = json.load(exc).get("error")
            except (ValueError, AttributeError):
                message = None
        raise RuntimeError(f"moloverlay HTTP {exc.code}: {message or exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"could not reach moloverlay at {url}: {exc.reason}") from exc
    sdf = result.get("aligned_sdf")
    if not isinstance(sdf, str):
        raise RuntimeError("the moloverlay server did not return aligned SDF")
    return [record + "$$$$\n" for record in re.split(r"(?m)^\$\$\$\$\n", sdf)[:-1]]


def moloverlay_screen(query, top_k=10, url=DEFAULT_URL):
    from pymol import cmd

    path = Path(query.strip('"\'')).expanduser()
    hits = _screen(path, top_k, url)
    cmd.load(str(path), cmd.get_unused_name("moloverlay_query", alwaysnumber=0))
    for rank, record in enumerate(hits, start=1):
        name = cmd.get_unused_name(f"moloverlay_hit_{rank:03d}", alwaysnumber=0)
        cmd.read_sdfstr(record, name)


def _chimerax_screen(session, query, top_k=10, url=DEFAULT_URL):
    from chimerax.core.commands import StringArg, run
    from chimerax.core.errors import UserError

    path = Path(query).expanduser()
    try:
        hits = _screen(path, top_k, url)
    except (OSError, ValueError, RuntimeError) as exc:
        raise UserError(str(exc)) from exc
    run(session, f"open {StringArg.unparse(str(path.resolve()))}")
    with tempfile.TemporaryDirectory() as temp:
        for rank, record in enumerate(hits, start=1):
            hit = Path(temp) / f"moloverlay_hit_{rank:03d}.sdf"
            hit.write_text(record, encoding="utf-8")
            run(session, f"open {StringArg.unparse(str(hit))}")


if "chimerax.core.session" in sys.modules and "session" in globals():
    if not 2 <= len(sys.argv) <= 4:
        from chimerax.core.errors import UserError

        raise UserError("usage: runscript moloverlay_viewer.py query.sdf [top_k [server_url]]")
    _chimerax_screen(session, *sys.argv[1:])
else:
    from pymol import cmd

    cmd.extend("moloverlay_screen", moloverlay_screen)
