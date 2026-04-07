from __future__ import annotations
from typing import List, Dict, Literal
from pydantic import BaseModel, Field, validator
import random

class ObservationModel(BaseModel):
    order_id: int
    amount: float
    user_history: List[float]
    risk_score: float = Field(0.0, ge=0.0, le=1.0)
    status: Literal["pending", "approved", "rejected"]
    flags: List[str]
    difficulty: Literal["easy", "medium", "hard"]
    step_count: int = 0
    analyzed: bool = False
    flagged: bool = False
    request_more_info: bool = False

    @validator("flags", pre=True, always=True)
    def default_flags(cls, v):
        return v or []

class StepResult(BaseModel):
    observation: ObservationModel
    reward: float = Field(ge=0.0, le=1.0)
    raw_reward: float
    done: bool
    scores: Dict[str, float]

class FraudDetectionEnv:
    def __init__(self):
        self.state: ObservationModel | None = None
        self.done: bool = False
        self.fraud_label: bool = False
        self.last_action: str | None = None

    def reset(self, difficulty: Literal["easy", "medium", "hard"] = "hard") -> ObservationModel:
        self.done = False
        self.last_action = None
        self.fraud_label = False

        order_id = random.randint(100000, 999999)
        amount = round(random.uniform(10.0, 1200.0), 2)
        user_history = [round(random.uniform(5.0, 950.0), 2) for _ in range(random.randint(5, 10))]
        flags = self._initial_flags(amount, user_history)

        self.state = ObservationModel(
            order_id=order_id,
            amount=amount,
            user_history=user_history,
            risk_score=0.0,
            status="pending",
            flags=flags,
            difficulty=difficulty,
            step_count=0,
            analyzed=False,
            flagged=False,
            request_more_info=False,
        )

        self.fraud_label = self._determine_ground_truth(order_id, amount, user_history, flags)
        return self.state

    def step(self, action: Literal["analyze_order", "flag_fraud", "approve_order", "reject_order", "request_more_info"]) -> StepResult:
        if self.state is None:
            raise ValueError("Environment must be reset before stepping.")
        if self.done:
            raise ValueError("Episode is already done. Call reset() to start a new episode.")

        self.state.step_count += 1
        self.last_action = action

        raw_reward = 0.0

        if action == "analyze_order":
            self.state.risk_score = self._compute_risk_score()
            self.state.flags = self._update_flags()
            self.state.analyzed = True
            raw_reward = 0.2

        elif action == "flag_fraud":
            self.state.flagged = True
            raw_reward = 0.3 if self.fraud_label else 0.0
            if self.state.difficulty in {"easy", "medium"}:
                self.done = True

        elif action == "approve_order":
            self.state.status = "approved"
            raw_reward = 0.5 if not self.fraud_label else -0.5
            self.done = True

        elif action == "reject_order":
            self.state.status = "rejected"
            raw_reward = 0.5 if self.fraud_label else -0.5
            self.done = True

        elif action == "request_more_info":
            self.state.request_more_info = True
            self.state.flags.append("info_requested")
            raw_reward = 0.0

        if self.state.status == "pending" and self.done is False and action in {"approve_order", "reject_order"}:
            self.done = True

        if self.state.status != "pending" and self.state.step_count == 0:
            self.done = True

        reward = self._normalize_reward(raw_reward)
        scores = self._compute_task_scores()
        return StepResult(observation=self.state, reward=reward, raw_reward=raw_reward, done=self.done, scores=scores)

    def _initial_flags(self, amount: float, history: List[float]) -> List[str]:
        flags = []
        if amount > 900:
            flags.append("high_amount")
        if len(set(history)) < len(history) * 0.6:
            flags.append("repeated_history")
        if max(history) > 800 and amount > 500:
            flags.append("sudden_spike")
        return flags

    def _determine_ground_truth(self, order_id: int, amount: float, history: List[float], flags: List[str]) -> bool:
        base_score = 0.0
        if amount > 800:
            base_score += 0.35
        if amount > sum(history) / len(history) * 3:
            base_score += 0.25
        if "sudden_spike" in flags:
            base_score += 0.2
        if "high_amount" in flags and len(history) >= 5:
            base_score += 0.15
        return base_score >= 0.65

    def _compute_risk_score(self) -> float:
        if self.state is None:
            return 0.0
        amount = self.state.amount
        average_history = sum(self.state.user_history) / len(self.state.user_history)
        volatility = max(self.state.user_history) - min(self.state.user_history)

        score = 0.0
        if amount > 900:
            score += 0.4
        if amount > average_history * 3:
            score += 0.25
        if volatility > average_history and amount > 400:
            score += 0.2
        if "sudden_spike" in self.state.flags:
            score += 0.15
        if "high_amount" in self.state.flags:
            score += 0.1

        return round(min(score, 1.0), 2)

    def _update_flags(self) -> List[str]:
        if self.state is None:
            return []
        flags = list(self.state.flags)
        if self.state.risk_score > 0.75 and "needs_investigation" not in flags:
            flags.append("needs_investigation")
        if self.state.risk_score < 0.2 and "low_risk" not in flags:
            flags.append("low_risk")
        return flags

    def _normalize_reward(self, raw_reward: float) -> float:
        normalized = min(max((raw_reward + 0.5) / 1.0, 0.0), 1.0)
        return round(normalized, 3)

    def _compute_task_scores(self) -> Dict[str, float]:
        if self.state is None:
            return {"easy": 0.0, "medium": 0.0, "hard": 0.0}

        easy = 0.0
        medium = 0.0
        hard = 0.0

        if self.done:
            classification_correct = self._action_matches_truth()
            easy = 1.0 if classification_correct else 0.0
            medium = 1.0 if self.state.analyzed and classification_correct else 0.0
            hard = 1.0 if self.state.analyzed and classification_correct and self.state.status != "pending" else 0.0

        elif self.state.analyzed:
            easy = 0.5
            medium = 0.5
            hard = 0.3

        return {"easy": round(easy, 3), "medium": round(medium, 3), "hard": round(hard, 3)}

    def _action_matches_truth(self) -> bool:
        if self.state is None:
            return False
        if self.last_action == "flag_fraud":
            return self.fraud_label
        if self.state.status == "approved":
            return not self.fraud_label
        if self.state.status == "rejected":
            return self.fraud_label
        return False

env_instance = FraudDetectionEnv()