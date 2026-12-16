"""FSDP workers for standard OPD + PPO ReOPD training."""

from verl.workers.opd.fsdp_workers import (
    FlowOPDActorRolloutWorker,
    RobOPDActorRolloutWorker,
    RobOPDTeacherWorker,
)
from verl.workers.opd.rollout import FlowOPDRollout
from verl.workers.reopd.actor import FlowDataParallelReOPDActor, RobDataParallelReOPDActor


class RobReOPDActorRolloutWorker(RobOPDActorRolloutWorker):
    """PPO/value worker reusing the standard OPD scoring contract."""

    def __init__(self, config, role, reopd_config, teacher_config):
        self.reopd_config = reopd_config
        super().__init__(
            config=config,
            role=role,
            opd_config=reopd_config,
            teacher_config=teacher_config,
        )

    def _create_actor(self):
        return RobDataParallelReOPDActor(
            config=self.config.actor,
            processor=self.processor,
            actor_module=self.actor_module_fsdp,
            actor_optimizer=self.actor_optimizer,
            value_head_optimizer=self.value_head_optimizer,
            opd_config=self.reopd_config,
        )


class FlowReOPDRollout(FlowOPDRollout):
    """Flow OPD rollout (teacher prefix, stored SDE transitions) that also returns values."""

    policy_only = False


class FlowReOPDActorRolloutWorker(FlowOPDActorRolloutWorker):
    """Flow PPO/value worker whose snapshot is the Flow OPD one."""

    def __init__(self, config, role, reopd_config, teacher_config):
        self.reopd_config = reopd_config
        super().__init__(
            config=config,
            role=role,
            opd_config=reopd_config,
            teacher_config=teacher_config,
        )

    def _uses_value_optimizer(self):
        """The value head learns the environment return, as in Flow RL."""
        return True

    def _create_actor(self):
        return FlowDataParallelReOPDActor(
            config=self.config.actor,
            processor=self.processor,
            actor_module=self.actor_module_fsdp,
            actor_optimizer=self.actor_optimizer,
            value_head_optimizer=self.value_head_optimizer,
            opd_config=self.reopd_config,
        )

    def _create_rollout(self):
        return FlowReOPDRollout(
            module=self.actor_module_fsdp,
            config=self.config.rollout,
            teacher_config=self.teacher_config,
            opd_config=self.reopd_config,
        )


class RobReOPDTeacherWorker(RobOPDTeacherWorker):
    """Frozen teacher using the standard token OPD scorer.

    With reopd.teacher_value it also returns the teacher value head V_T(s) of the same
    forward, used only for the critic/values/* diagnostics (OFT only). Flow teachers
    use the inherited Flow scorer.
    """

    def __init__(self, config, reopd_config, policy_config):
        self.reopd_config = reopd_config
        super().__init__(
            config=config,
            opd_config=reopd_config,
            policy_config=policy_config,
        )
        self.return_teacher_values = bool(reopd_config.get("teacher_value", False))

    def _extra_teacher_outputs(self, micro_batch, log_probs, values, batch_size, trajectory_length):
        outputs = {}
        if self.return_teacher_values:
            # value_choice position of the teacher's own prompt: V_T(s), not Q(s, a).
            if values is None or values.numel() != batch_size * trajectory_length:
                raise ValueError("Teacher forward did not return one value per decision.")
            outputs["teacher_values"] = values.float().reshape(batch_size, trajectory_length)
        return outputs
