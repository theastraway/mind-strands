"""python -m mind_agent "your message" -- one turn with the MIND memory agent."""

import sys

from .agent import build_agent


def main() -> int:
    prompt = " ".join(sys.argv[1:]) or "What do you remember about me?"
    build_agent()(prompt)  # Strands streams the reply to stdout
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
