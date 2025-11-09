from src.agent import agent
from src.custom_types import Context


def main():
    # Run agent
    # `thread_id` is a unique identifier for a given conversation.
    config = {"configurable": {"thread_id": "13"}}

    response = agent.invoke(
        # {"messages": [{"role": "user", "content": "what is the weather outside?"}]},
        {"messages": [{"role": "user", "content": "Sam and Pam are 20 miles apart. If they walk towards each other at speeds of 3 kilometers per hour and 2 kilometers per hour respectively, how long will it take for them to meet?"}]},
        config=config,
        context=Context(user_id="1")
    )

    # print("Full response:", response)
    print("\n===Last message===\n", response['messages'][-1].content)

    print("\n===Raw Response===\n", response['messages'][-1])
    # print(response['structured_response'])


if __name__ == "__main__":
    main()
