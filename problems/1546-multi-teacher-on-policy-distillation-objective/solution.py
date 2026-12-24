import numpy as np

def multi_teacher_opd(student_logp, teacher_logp, weights):
    """
    Multi-teacher on-policy distillation objective, report equation (29).

    student_logp: (T, V) student log-probabilities at each position of a student-sampled trajectory
    teacher_logp: (N, T, V) log-probabilities of N teachers at the same positions
    weights:      (N,) teacher weights w_i

    Returns {"per_teacher": (N, T) unweighted KL(pi_theta || pi_Ei),
             "per_position": (T,) sum_i w_i KL_i,
             "mean": float mean over positions,
             "grad": (T, V) gradient of per_position[t] w.r.t. the student logits}.
    """
    student_logp = np.asarray(student_logp, dtype=float)
    teacher_logp = np.asarray(teacher_logp, dtype=float)
    weights = np.asarray(weights, dtype=float)

    # p_t(v) = exp(student_logp[t, v]), shape (T, V)
    p = np.exp(student_logp)

    # Log-ratio: log p_t(v) - log q_{i,t}(v), shape (N, T, V)
    log_ratio = student_logp[None, :, :] - teacher_logp

    # Unweighted reverse KL_{i,t} = sum_v p_t(v) * [log p_t(v) - log q_{i,t}(v)], shape (N, T)
    per_teacher = np.sum(p[None, :, :] * log_ratio, axis=-1)

    # Weighted sum across N teachers at each position t, shape (T,)
    per_position = np.tensordot(weights, per_teacher, axes=(0, 0))

    # Mean loss across all T trajectory positions
    mean_loss = float(np.mean(per_position))

    # Gradient w.r.t. student logits z_{t,v}:
    # sum_i w_i * p_t(v) * (log_ratio_{i,t,v} - KL_{i,t}), shape (T, V)
    teacher_grad = p[None, :, :] * (log_ratio - per_teacher[:, :, None])
    grad = np.tensordot(weights, teacher_grad, axes=(0, 0))

    return {
        "per_teacher": per_teacher,
        "per_position": per_position,
        "mean": mean_loss,
        "grad": grad,
    }