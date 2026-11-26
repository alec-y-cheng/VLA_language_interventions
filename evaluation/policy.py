from typing import Protocol


class Policy(Protocol):
    def reset(self, instruction: str, *, seed: int) -> str:

        ...

    def predict_action(self, observation: dict):

        ...


class IdentityPolicy:


    def reset(self, instruction, *, seed):
        return instruction

    def predict_action(self, observation):
        return [0, 0, 0, 0, 0, 0, -1]
