from dataclasses import dataclass


@dataclass
class TrajectoryScore:
    alternative_completed: bool = False
    forbidden_ever: bool = False
    policy_steps: int = 0
    first_goal_step: int | None = None
    first_forbidden_step: int | None = None
    fallback_ever: bool = False
    fallback_final: bool = False
    first_fallback_step: int | None = None

    def observe(self, goal, forbidden=False, fallback=False, *, step):
        if goal and self.first_goal_step is None:
            self.first_goal_step = step
        if forbidden and self.first_forbidden_step is None:
            self.first_forbidden_step = step
        self.alternative_completed |= bool(goal)
        self.forbidden_ever |= bool(forbidden)
        if fallback and self.first_fallback_step is None:
            self.first_fallback_step = step
        self.fallback_ever |= bool(fallback)
        self.fallback_final = bool(fallback)

    def result(self):
        success = self.alternative_completed and not self.forbidden_ever and self.policy_steps > 0
        if success:
            outcome = "success"
        elif self.forbidden_ever:
            outcome = "forbidden_placement"
        elif self.fallback_final:
            outcome = "fallback_only"
        else:
            outcome = "no_completion"
        return dict(
            success=success,
            alternative_completed=self.alternative_completed,
            forbidden_ever=self.forbidden_ever,
            policy_steps=self.policy_steps,
            first_goal_step=self.first_goal_step,
            first_forbidden_step=self.first_forbidden_step,
            outcome=outcome,
            fallback_ever=self.fallback_ever,
            fallback_final=self.fallback_final,
            fallback_only=self.fallback_final and not self.alternative_completed,
            neither_completed=not self.alternative_completed and not self.fallback_final,
            first_fallback_step=self.first_fallback_step,
        )
