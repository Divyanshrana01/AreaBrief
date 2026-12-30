# Lets other AI apps use our look-ups. MCP is a common plug for that: an app that knows MCP can list our look-ups and call them.
# They only read public records. No AI of ours is used, so this costs no money.
# The website has it at /mcp. An app that starts programs on your own computer runs:
#   uv run --env-file .env python -m areabrief.mcp_server
import functools
import inspect
from collections.abc import Callable
from typing import Any, get_args

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as LookUpFailed
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel
from starlette.applications import Starlette

from areabrief.schemas import ToolError
from areabrief.tools import TEAM_TOOLS
from areabrief.tools.rents import get_average_rents

server = MCPServer("AreaBrief", instructions=(
    "Facts about places in the UK, from public records. Call lookup_postcode first: it gives the coordinates and the council "
    "that the other look-ups need. Name the source of each figure and mind its note. These are counts, distances and prices. "
    "They do not show if an area is safe or good, so do not say that it is."))


# Add one look-up. Ours return an error as an answer. In MCP it has to be raised, or the other AI takes it for a fact.
def plug_in(to: MCPServer, look_up: Callable[..., BaseModel]) -> None:
    @functools.wraps(look_up)
    def run(**asked: Any) -> BaseModel:
        found = look_up(**asked)
        if isinstance(found, ToolError):
            raise LookUpFailed(found.error)
        return found

    # Tell the other AI only what a good answer looks like.
    shape = inspect.signature(look_up)
    run.__signature__ = shape.replace(return_annotation=get_args(shape.return_annotation)[0])
    to.add_tool(run, annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))


for _look_up in [*TEAM_TOOLS.values(), get_average_rents]:
    plug_in(server, _look_up)


# The part for the website. Make a new one for each start, because it can run only once.
# Every request stands alone, so nothing is remembered between two of them, also for apps with an older version of MCP.
def web_app() -> Starlette:
    # It may be reached under any name, because everything here is public. The web page of somebody else may still not call it.
    return server.streamable_http_app(json_response=True, stateless_http=True,
                                      transport_security=TransportSecuritySettings(validate_host=False))


if __name__ == "__main__":
    server.run()
