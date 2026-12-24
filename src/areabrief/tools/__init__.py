# One list of every tool, so the agent, the baselines and the evals all use the same set.
from areabrief.tools.collisions import get_collisions
from areabrief.tools.crime import get_crime
from areabrief.tools.groceries import nearby_groceries
from areabrief.tools.postcode import lookup_postcode
from areabrief.tools.sale_prices import get_sale_prices
from areabrief.tools.stations import nearest_stations

# Tool name -> function. The LLM asks for a tool by name, and this finds the function to run.
TOOLS = {
    tool.__name__: tool
    for tool in [
        lookup_postcode,
        get_crime,
        get_sale_prices,
        get_collisions,
        nearest_stations,
        nearby_groceries,
    ]
}
