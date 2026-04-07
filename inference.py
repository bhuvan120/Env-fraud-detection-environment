import json
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from server.env import FraudDetectionEnv, ObservationModel, StepResult


def run_baseline(difficulty: str = "hard") -> None:
    print("[START]")
    env = FraudDetectionEnv()
    observation = env.reset(difficulty)
    print(f"[STEP] action=reset observation={json.dumps(observation.model_dump())} reward=0.0 done=False")

    done = False
    while not done:
        if not observation.analyzed:
            action = "analyze_order"
        else:
            action = "reject_order" if observation.risk_score > 0.7 else "approve_order"

        step_result: StepResult = env.step(action)
        observation = step_result.observation
        done = step_result.done
        print(
            f"[STEP] action={action} observation={json.dumps(observation.model_dump())} "
            f"reward={step_result.reward} done={done}"
        )

    print("[END]")


if __name__ == "__main__":
    run_baseline()