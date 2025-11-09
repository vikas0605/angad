from langchain.agents.middleware import before_model
from langchain.agents.middleware import AgentState
from langgraph.runtime import Runtime
from typing import Any


@before_model
def _log_before_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    print(f"\n==Agent State ==\n")
    for m in state['messages']:
        print(f"\n- {m.__class__.__name__}:")
        for k in m.__dict__:
            print(f"    {k}: {getattr(m, k)}")
    return None