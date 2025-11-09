from dataclasses import dataclass


# Define context schema
@dataclass
class Context:
    """Custom runtime context schema."""
    user_id: str

# Define response format
@dataclass
class ResponseFormat:
    """Response schema for the agent."""
    # # A punny response (always required)
    # punny_response: str
    # # Any interesting information about the weather if available
    # weather_conditions: str | None = None
    final_response: str
    misc_info: str | None = None