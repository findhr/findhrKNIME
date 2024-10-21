from typing import List
from pandas import DataFrame
import scipy.optimize as optim
import numpy as np
from src.utils.fairness_utils import get_x_hat_y_hat, lfr_optim_objective

class LearningFairRepresentation:
    def __init__(self, cluster: int,
                 weight_ax: float,
                 weight_ay: float,
                 weight_az: float,
                 seed: int | None):
        """
        :param cluster:
        :param weight_ax, weight_ay, weight_az: Loss weights
        """
        self.cluster = cluster
        self.weight_ax = weight_ax
        self.weight_ay = weight_ay
        self.weight_az = weight_az
        self.seed = seed

        self.w = None  # first k parameters of the learned_model
        self.prototypes = None  # the rest of parameters of the learned_model
        self.learned_model = None  # parameters trained by optimisation

    def fit(self,
            df: DataFrame,
            not_sensitive_cols: List[str],
            score_col: str,
            sensitive_col: str,
            max_iter: int = 5000,
            max_fun: int = 5000):

        if self.seed is not None:
            np.random.seed(self.seed)

        not_sensitive_cols_dim = len(not_sensitive_cols)  # number of not sensitive cols
        groups = df[sensitive_col].unique()  # ndarray of unique values
        if len(groups) > 2:
            raise f"Only binary groups are supported for {sensitive_col}."

        # dataframes partitioned by unique values of the sensitive column
        group_1 = df.query(f"{sensitive_col} == '{groups[0]}'")
        group_2 = df.query(f"{sensitive_col} == '{groups[1]}'")

        # values of dataframes partitioned by unique values of the not sensitive column
        not_sensitive_group_1 = group_1[not_sensitive_cols].values  # ndarray multi-dimensional
        not_sensitive_group_2 = group_2[not_sensitive_cols].values  # ndarray multi-dimensional

        scores_group_1 = group_1[score_col].values  # ndarray 1-dim
        scores_group_2 = group_2[score_col].values  # ndarray 1-dim

        # Initialise the LFR_module optim objective parameters
        # parameters_initialisation is divided into 2 parts: from 0 to cluster and from cluster to end; 0 to cluster
        # will actually be used as an array, the rest is initialised as a vector and will be transformed into an array
        # where we have for columns the clusters and for rows the number of not sensitive columns
        parameters_initialization = np.random.uniform(size=self.cluster + not_sensitive_cols_dim * self.cluster)

        list1_ = [(0, 1)] * self.cluster
        list2_ = [(None, None)] * not_sensitive_cols_dim * self.cluster
        bnd = list1_ + list2_

        self.learned_model = optim.fmin_l_bfgs_b(lfr_optim_objective,
                                                 x0=parameters_initialization,
                                                 epsilon=1e-5,
                                                 args=(not_sensitive_group_1, not_sensitive_group_2, scores_group_1,
                                                       scores_group_2, not_sensitive_cols_dim, self.cluster,
                                                       self.weight_ax, self.weight_ay, self.weight_az),
                                                 bounds=bnd,
                                                 approx_grad=True,
                                                 maxfun=max_fun,
                                                 maxiter=max_iter,
                                                 disp=0)[0]

        self.w = self.learned_model[:self.cluster]
        self.prototypes = self.learned_model[self.cluster:].reshape((self.cluster, not_sensitive_cols_dim))

        return self

    def transform(self,
                  df: DataFrame,
                  not_sensitive_cols: List[str]):
        """
        Using the pre-processing fairness model it generates the fair data representation for data using
        learned model parameters.

        """

        if self.seed is not None:
            np.random.seed(self.seed)

        not_sensitive_data = df[not_sensitive_cols].values
        _, features_hat, labels_hat = get_x_hat_y_hat(self.prototypes, self.w, not_sensitive_data)

        return features_hat
