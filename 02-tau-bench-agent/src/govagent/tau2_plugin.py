"""Register the agent with tau2's registry under the name `governed_react`."""
AGENT_NAME = "governed_react"


def register() -> None:
    from tau2.registry import registry

    from .agent import create_governed_agent
    if registry.get_agent_factory(AGENT_NAME) is None:
        registry.register_agent_factory(create_governed_agent, AGENT_NAME)
