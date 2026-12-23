# Pydantic checks that data has the right fields and types.
from pydantic import BaseModel


# What every tool returns when something goes wrong.
# The model reads this message and can react, instead of the whole run crashing.
class ToolError(BaseModel):
    error: str
