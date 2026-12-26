"""Run the example batch through the agent."""

import json
from pathlib import Path

from agent_lab.quality_agent import QualityAgent


def main() -> None:
    cases = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
    agent = QualityAgent()
    task = agent.submit(cases[2]["batch"])
    print("submitted:", task.status, task.task_id)
    print("result:", json.dumps(agent.process(task.task_id).as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
