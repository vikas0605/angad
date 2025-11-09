import re
from langchain.tools import tool


@tool
def calculate(expr: str) -> str:
    """Evaluate a mathematical expression."""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expr):
        raise ValueError("unsafe expression")
    try:
        val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
    except Exception as e:
        raise ValueError(f"bad expression: {e}")
    return str(val)