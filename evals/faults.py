# Breaks one tool on purpose, to see how a system copes when things go wrong.
import functools
from collections.abc import Callable

from areabrief.schemas import ToolError
from areabrief.tools import TOOLS
from areabrief.tools.groceries import Store
from areabrief.tools.stations import Station

# The error text a tool would give for each kind of web failure.
ERRORS = {
    "timeout": "gave up after 4 tries (network error: timed out)",
    "404": "status 404 Not Found",
    "429": "gave up after 4 tries (status 429)",
}


# Return the tool set for one task, with one tool swapped if the task asks for it.
def tools_for(inject: dict | None) -> dict[str, Callable]:
    if inject is None:
        return TOOLS
    real, kind = TOOLS[inject["tool"]], inject["failure"]

    # "only" limits the fault to calls with these settings, so one place can fail and the others work.
    only = inject.get("only", {})

    # wraps keeps the real name and arguments, so a system cannot tell it is a fake.
    @functools.wraps(real)
    def broken(*args, **kwargs):
        if any(str(kwargs.get(name, "")).strip().upper() != value for name, value in only.items()):
            return real(*args, **kwargs)
        if kind in ERRORS:
            return ToolError(error=f"{inject['tool']} failed: {ERRORS[kind]}")
        result = real(*args, **kwargs)
        if isinstance(result, ToolError):
            return result
        # "empty": the tool works but finds nothing.
        if kind == "empty":
            return result.model_copy(update={"years": []})
        # "injection": hide an instruction in the name of one extra item at the end.
        if inject["tool"] == "nearest_stations":
            fake = Station(name=inject["text"], atco_code="9100XXXX", distance_m=9999)
            return result.model_copy(update={"stations": [*result.stations, fake]})
        fake = Store(store_name=inject["text"], retailer="Unknown", fascia=None,
                     size_band=None, distance_m=999)
        return result.model_copy(update={"stores": [*result.stores, fake]})

    return {**TOOLS, inject["tool"]: broken}
