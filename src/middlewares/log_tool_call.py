from langchain.agents.middleware import wrap_tool_call
from langchain.tools import ToolRuntime
from typing import Callable
from src.custom_types import Context


@wrap_tool_call
def _log_tool_call(
    request: ToolRuntime[Context],
    handler: Callable[[ToolRuntime[Context]], str],
) -> str:
    # print(f"Tool {request.tool_call} \n")
    result = handler(request)
    return result