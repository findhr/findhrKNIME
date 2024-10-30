from scipy.spatial.distance import cdist
from scipy.special import softmax
import numpy as np


def get_x_hat_y_hat(prototypes, w, x):
    m = softmax(-cdist(x, prototypes), axis=1)
    x_hat = np.matmul(m, prototypes)
    y_hat = np.clip(
        np.matmul(m, w.reshape((-1, 1))),
        np.finfo(float).eps,
        1.0 - np.finfo(float).eps
    )
    return m, x_hat, y_hat


def lfr_optim_objective(parameters,  # parameters_initialization
                        features_group_1,  # ndarray multi-dimensional
                        features_group_2,  # ndarray multi-dimensional
                        scores_group_1,  # ndarray multi-dimensional
                        scores_group_2,  # ndarray multi-dimensional
                        features_dim,
                        k,
                        ax,
                        ay,
                        az):
    num_privileged, _ = features_group_2.shape

    w = parameters[:k]
    prototypes = parameters[k:].reshape((k, features_dim))

    lx = 0
    ly = 0
    lz = 0

    m_group_1, x_hat_group_1, y_hat_group_1 = get_x_hat_y_hat(prototypes, w, features_group_1)
    m_group_2, x_hat_group_2, y_hat_group_2 = get_x_hat_y_hat(prototypes, w, features_group_2)

    y_hat = np.concatenate([y_hat_group_1, y_hat_group_2], axis=0)
    y = np.concatenate([scores_group_1.reshape((-1, 1)), scores_group_2.reshape((-1, 1))], axis=0)

    lx = lx + np.mean((x_hat_group_1 - features_group_1) ** 2) + np.mean((x_hat_group_2 - features_group_2) ** 2)
    lz = lz + np.mean(abs(np.mean(m_group_1, axis=0) - np.mean(m_group_2, axis=0)))
    ly = ly + (- np.mean(y * np.log(y_hat) + (1. - y) * np.log(1. - y_hat)))

    total_loss = ax * lx + ay * ly + az * lz

    return total_loss
