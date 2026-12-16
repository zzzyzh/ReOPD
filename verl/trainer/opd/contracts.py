"""Internal DataProto field contracts for OPD and rollout policy snapshots."""


# Executed action bins, scored for every objective: the student copy is the
# pre-update snapshot and the teacher copy is scored on the same bins.
OPD_STUDENT_SAMPLED_LOG_PROBS = "student_sampled_action_log_probs"
OPD_TEACHER_SAMPLED_LOG_PROBS = "teacher_sampled_action_log_probs"

# Flow snapshots describe the same selected SDE transition, not endpoint density;
# teacher and student must share its covariance.
OPD_TRANSITION_STD = "opd_transition_std"
# Student-snapshot and teacher means of that transition; diagnostics only (the
# per-coordinate KL K_j of opd/flow_* metrics), never part of an advantage.
OPD_TRANSITION_MEAN = "opd_transition_mean"
OPD_TEACHER_TRANSITION_MEAN = "opd_teacher_transition_mean"

# The second executed SDE step of a Flow OPD or ReOPD decision, in the same roles.
OPD_SECOND_STUDENT_LOG_PROBS = "opd_second_student_log_probs"
OPD_SECOND_TRANSITION_STD = "opd_second_transition_std"
OPD_SECOND_TRANSITION_MEAN = "opd_second_transition_mean"
OPD_SECOND_TEACHER_TRANSITION_MEAN = "opd_second_teacher_transition_mean"
OPD_SECOND_RM_SCORES = "opd_second_rm_scores"

# Candidate support assembled by the selected top_k_strategy. The student log-probs
# are normalized over the full 256-bin action vocabulary.
OPD_UNION_ACTION_IDS = "union_top_k_action_ids"
OPD_UNION_STUDENT_LOG_PROBS = "union_top_k_log_probs"
OPD_UNION_VALID_MASK = "opd_valid_mask"
