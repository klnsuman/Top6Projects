"""`python -m govagent.bench <tau2 run args>`: tau2's own CLI with our agent registered.

Everything after the module name is passed to `tau2` unchanged, so the official benchmark machinery
(frozen task subsets, pinned bindings, evaluator, pass^k) is what scores the agent. Example:

    python -m govagent.bench run --benchmark text --language en --domain airline \\
        --agent governed_react --agent-llm claude-opus-5-5 --num-trials 4 --save-to airline-gov
"""
import sys

from govagent.tau2_plugin import register


def main() -> None:
    register()
    from tau2.cli import main as tau2_main
    sys.argv = ["tau2", *sys.argv[1:]]
    tau2_main()


if __name__ == "__main__":
    main()
