"""Talk to the governed agent yourself, against the real tau2 domain database.

You play the customer. When the agent wants to change something, you are also the supervisor: the gate
prints the action, the policy checks, and asks you to approve. That is the HITL sign-off path a
production deployment would route to a reviewer queue / Slack button instead of a terminal prompt.

    python -m govagent.runtime.chat --domain airline                 # human signs off on high-risk writes
    python -m govagent.runtime.chat --domain retail --approver human # sign off on every write
    python -m govagent.runtime.chat --domain airline --task 19       # start from a benchmark task's state
                                                                     # (prints the scenario to role-play)
Type 'quit' to end. Requires Claude credentials (ANTHROPIC_API_KEY or `ant auth login`).
"""
from __future__ import annotations

import argparse
import json

from tau2.data_model.message import MultiToolMessage, UserMessage
from tau2.orchestrator.orchestrator import DEFAULT_FIRST_AGENT_MESSAGE
from tau2.runner import build_environment, get_tasks

from ..agent import GovernedReActAgent
from ..config import AgentConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["airline", "retail", "telecom"], default="airline")
    ap.add_argument("--task", help="load this task's initial state and show its customer scenario")
    ap.add_argument("--approver", default="human_on_risk", choices=["human", "human_on_risk", "auto", "deny_all"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default=None)
    a = ap.parse_args()

    env = build_environment(a.domain)
    task = None
    if a.task:
        task = get_tasks(a.domain, task_ids=[a.task])[0]
        st = task.initial_state
        if st:
            env.set_state(st.initialization_data, st.initialization_actions, st.message_history or [])
        print("\n--- your role (from the benchmark task) ---")
        print(json.dumps(task.user_scenario.instructions.model_dump()
                         if hasattr(task.user_scenario.instructions, "model_dump")
                         else task.user_scenario.instructions, indent=2))

    cfg = AgentConfig.from_env(approver=a.approver, model=a.model, effort=a.effort)
    agent = GovernedReActAgent(tools=env.get_tools(), domain_policy=env.get_policy(), task=task, config=cfg)
    state = agent.get_init_state([DEFAULT_FIRST_AGENT_MESSAGE])
    print(f"\n[{a.domain} | {cfg.model} | effort={cfg.effort} | approver={cfg.approver}]  traces -> {agent.trace_path}")
    print(f"agent> {DEFAULT_FIRST_AGENT_MESSAGE.content}")
    try:
        while True:
            text = input("you> ").strip()
            if text.lower() in ("quit", "exit"):
                break
            msg = UserMessage(role="user", content=text)
            while True:   # let the agent work (tool calls) until it speaks to you
                out, state = agent.generate_next_message(msg, state)
                if not out.tool_calls:
                    print(f"agent> {out.content}")
                    break
                results = []
                for tc in out.tool_calls:
                    print(f"   · {tc.name}({json.dumps(tc.arguments)[:120]})")
                    results.append(env.get_response(tc))
                msg = results[0] if len(results) == 1 else MultiToolMessage(role="tool", tool_messages=results)
    finally:
        agent.stop(None, state)
        print(f"stats: {state.stats}")


if __name__ == "__main__":
    main()
