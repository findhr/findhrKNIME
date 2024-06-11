"""
Learning fair representations | Version: 0.1.0 | Author: Daniela Rotelli | Collaborator: Andrea Iommi | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
from scipy.spatial.distance import cdist
from scipy.special import softmax
import numpy as np
from typing import List
from pandas import DataFrame
import scipy.optimize as optim
import pickle
import math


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
                        features_group_1,   # ndarray multi-dimensional
                        features_group_2,   # ndarray multi-dimensional
                        scores_group_1,  # ndarray multi-dimensional
                        scores_group_2,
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

    for x_group_unprivileged, y_group_unprivileged in zip(features_group_1, scores_group_1):
        t_ = get_x_hat_y_hat(prototypes, w, x_group_unprivileged.reshape(1, features_dim))
        m_unprivileged, x_hat_unprivileged, y_hat_unprivileged = t_

        t_ = get_x_hat_y_hat(prototypes, w, features_group_2)
        m_privileged, x_hat_privileged, y_hat_privileged = t_

        y_hat = np.concatenate([y_hat_unprivileged, y_hat_privileged], axis=0)
        y = np.concatenate([y_group_unprivileged.reshape((-1, 1)), scores_group_2.reshape((-1, 1))], axis=0)

        lx = lx + np.mean((x_hat_unprivileged - x_group_unprivileged) ** 2) + np.mean(
            (x_hat_privileged - features_group_2) ** 2)
        lz = lz + np.mean(abs(np.mean(m_unprivileged, axis=0) - np.mean(m_privileged, axis=0)))
        ly = ly + (- np.mean(y * np.log(y_hat) + (1. - y) * np.log(1. - y_hat)))

    total_loss = ax * lx + ay * ly + az * lz

    return total_loss

class LearningFairRepresentation:
    def __init__(self, cluster: int,
                 weight_ax: float,
                 weight_ay: float,
                 weight_az: float,
                 seed: int):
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
        not_sensitive_group_1 = group_1[not_sensitive_cols].values # ndarray multi-dimentional
        not_sensitive_group_2 = group_2[not_sensitive_cols].values # ndarray multi-dimentional

        scores_group_1 = group_1[score_col].values # ndarray 1-dim
        scores_group_2 = group_2[score_col].values # ndarray 1-dim

        # Initialize the LFR_module optim objective parameters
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


# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="fairness",
    name="Fairness Extension",
    description="",
    icon="icons/fairness_icon.png",
    after="matching"
)


#####################
#####################
#### LFR LEARNER ####
#####################
#####################

@knext.parameter_group(label="Node Parameter Settings")
class MyParameters:
    """
    Settings to configure how the node should work.
    """

    # Filter numeric columns visible in the column_param
    @staticmethod
    def is_numerical(column):
        ktype = column.ktype == knext.int32() or column.ktype == knext.int64() or column.ktype == knext.double()
        return ktype

    # Filter numeric columns visible in the column_param
    @staticmethod
    def is_int(column):
        ktype = column.ktype == knext.int32() or column.ktype == knext.int64()
        return ktype

    sensitive_column = knext.ColumnParameter(
        label="Sensitive Column",
        description="""
        Column representing the sensitive information. The algorithm only supports binary groups.
        """,
        column_filter=is_int,
        include_row_key=False,
        include_none_column=False
    )

    score_column = knext.ColumnParameter(
        label="Score Column",
        description="""
        Score column of the table. Since the fairness algorithm necessitates a binary score 
        (positive integers), if the score is not binary, the values will be converted into binary according to the 
        specified threshold.

        """,
        column_filter=is_numerical,
        include_row_key=False,
        include_none_column=False
    )

    # qid_column = knext.ColumnParameter(
    #     label="Query Id Column",
    #     description="""
    #     Query Id Column.
    #     Unlike search engine data, Query IDs and Document IDs are not always needed for specific use cases.
    #     However, we can treat the first column as queries and the second one as documents.
    #     One search query can be associated with multiple documents. The idea is that data in the first column can
    #     interact with many data points in the second column.
    #
    #     **Note**: The feature values have to be integers. This column can't be None.
    #
    #     """,
    #     port_index=0,
    #     column_filter=is_int,
    #     include_row_key=False,
    #     include_none_column=False)

    not_sensitive_columns = knext.MultiColumnParameter(
        label=" Not sensitive column names of the dataset",
        description="""
        List of columns representing the not sensitive data to be transformed. 
        The query id, the score and the document id should be removed.
        """,
    )

    threshold = knext.DoubleParameter(
        label="Threshold",
        description="""
        Ciascuna istanza in base al suo score se è positiva o negativa.
        Perché LFR vuole non uno score numerico ma una label binaria
        Quindi considero positivi tutti quelli che hanno lo score maggiore della threshold e negativi gli altri
        
        0.8 if [0,1] 
        
        """,
        min_value=0,
        max_value=1,
        default_value=0.8,
    )

    k = knext.IntParameter(
        label="k",
        description="""
             Number of prototypes. Integer, default value=10.
            """,
        default_value=10,
    )

    ax = knext.DoubleParameter(
        label="Ax",
        description="""
        Input reconstruction quality term weight. Hyperparameter for Lx, the data loss that should be optimised for 
        keeping the new representations as close as possible to the original ones. 
        Float, default value= 0.01
        """,
        default_value=0.01,
    )

    ay = knext.DoubleParameter(
        label="Ay",
        description="""
        Fairness constraint term weight. Hyperparameter for Ly, the utility loss that should ensure that 
        representations are still useful (the utility loss only accounts for binary relevance values). 
        Float, default value= 0.1
        """,
        default_value=0.1,
    )

    az = knext.DoubleParameter(
        label="Az",
        description="""
        Output prediction error. Hyperparameter for Lz, the group fairness loss. 
        Float, default value= 0.5
            """,
        default_value=0.5,
    )

    check_seed = knext.BoolParameter(
        label="Tick to use the seed for reproducibility",
        description="""
            The seed controls the data shuffle before the split is applied. 
            """,
        default_value=False
    )
    # this parameter gets disabled if check_seed is False and enabled if True
    seed = knext.IntParameter(
        label="Enter the seed",
        description="""
            Enter an integer to get output that is consistent throughout several function calls.
            """,
        default_value=0,
        min_value=0,
    ).rule(knext.OneOf(check_seed, [False]), knext.Effect.DISABLE)

    @staticmethod
    def validate(values):
        if values['sensitive_column'] is None and values['score_column'] is None:
            raise knext.InvalidParametersError(
                "The sensitive and the score columns must be selected. Please reconfigure the node.")

        if len(values['not_sensitive_columns']) == 0:
            raise knext.InvalidParametersError(
                "At least one column of the dataset must be selected. Please reconfigure the node.")


# BinaryPortObjectSpecs have an ID that is used to ensure that only ports with equal ID can be connected.
BINARY_PORT_ID = '24'

@knext.node(name="LFR Learner",
            node_type=knext.NodeType.LEARNER,
            icon_path="icons/lfr_icon.png",
            category=category)
@knext.input_table(
    name="Input Table",
    description=
    """
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """,
)
@knext.output_binary(
    name="Data Model Output",
    description=
    """
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """,
    id=BINARY_PORT_ID)

class LFRFit(knext.PythonNode):
    """
    Learning fair representations is a pre-processing technique that finds a
    latent representation which encodes the data well but obfuscates information
    about protected attributes [1].
    References:
       [1] R. Zemel, Y. Wu, K. Swersky, T. Pitassi, and C. Dwork,  "Learning
       Fair Representations." International Conference on Machine Learning, 2013.
       Based on code from https://github.com/zjelveh/learning-fair-representations

    Source: https://github.com/findhr/findhrAPI/blob/main/src/findhr/fairness/modules/LFR_module/LFR.py
    """

    parameters = MyParameters()

    # def configure(self, config_context: knext.ConfigurationContext, *inputs) -> knext.BinaryPortObjectSpec:
    def configure(self, config_context: knext.ConfigurationContext,
                  input_table_schema: knext.Schema) -> knext.BinaryPortObjectSpec:

        config_context.set_warning(
            "Warning: The algorithm only supports binary groups."
            "Please check that the sensitive column has binary labels.")
        # return super().configure(config_context, *inputs)
        return knext.BinaryPortObjectSpec(id=BINARY_PORT_ID)

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.Table:

        # convert the input table to pandas dataframe
        input_table = input_table.to_pandas()
        # input_table = input_table[sensitive_cols]  # if multiple sensitive columns are selected

        k_ = self.parameters.k
        ax_ = self.parameters.ax
        ay_ = self.parameters.ay
        az_ = self.parameters.az
        threshold = self.parameters.threshold
        input_seed = self.parameters.seed
        score_column = self.parameters.score_column
        sensitive_column = self.parameters.sensitive_column
        not_sensitive_columns = self.parameters.not_sensitive_columns
        # query_column = self.parameters.qid_column

        model = LearningFairRepresentation(cluster=k_,
                                           weight_ax=ax_,
                                           weight_ay=ay_,
                                           weight_az=az_,
                                           seed=input_seed)

        data_fair = input_table.copy()

        not_sensitive_columns = list(not_sensitive_columns)
        #not_sensitive_columns.append(score_column)

        # binarise the score
        data_fair[score_column] = data_fair[score_column].apply(
             lambda x: 1 if x > threshold else 0)

        # fit the model
        model.fit(df=data_fair,
                  not_sensitive_cols=not_sensitive_columns,
                  score_col=score_column,
                  sensitive_col=sensitive_column)

        # return self.column_filter.apply(input_table)   # if multiple columns are selected

        return pickle.dumps(model)



#######################
#######################
#### LFR PREDICTOR ####
#######################
#######################

@knext.parameter_group(label="Node Parameter Settings")
class MyParameters:
    """
    Settings to configure how the node should work.
    """

    not_sensitive_columns = knext.MultiColumnParameter(
        label="Not sensitive column names of the dataset",
        description="""
        List of columns representing the not sensitive data to be transformed. 
        The query id, the score and the document id should be removed.
        """,
        port_index=1,
    )
    score_column = knext.ColumnParameter(
        label="Score Column",
        description="""
        Score column of the table. Since the fairness algorithm necessitates a binary score 
        (positive integers), if the score is not binary, the values will be converted into binary according to the 
        specified threshold.

        """,
        port_index=1,
        include_row_key=False,
        include_none_column=False
    )
    check_seed = knext.BoolParameter(
        label="Tick to use the seed for reproducibility",
        description="""
            The seed controls the data shuffle before the split is applied. 
            """,
        default_value=False
    )
    # this parameter gets disabled if check_seed is False and enabled if True
    seed = knext.IntParameter(
        label="Enter the seed",
        description="""
            Enter an integer to get output that is consistent throughout several function calls.
            """,
        default_value=0,
        min_value=0,
    ).rule(knext.OneOf(check_seed, [False]), knext.Effect.DISABLE)

    @staticmethod
    def validate(values):

        if len(values['not_sensitive_columns']) == 0:
            raise knext.InvalidParametersError(
                "At least one column of the dataset must be selected. Please reconfigure the node.")


# BinaryPortObjectSpecs have an ID that is used to ensure that only ports with equal ID can be connected.
BINARY_PORT_ID = '24'

@knext.node(name="LFR Transformer",
            node_type=knext.NodeType.PREDICTOR,
            icon_path="icons/lfr_icon.png",
            category=category)
@knext.input_binary(
    name="Trained model input",
    description="""
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """,
    id=BINARY_PORT_ID)

@knext.input_table(
    name="Input Table",
    description="""
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """,
)
@knext.output_table(
    name="Data Model output",
    description="""

    """
)

class LFRTransform(knext.PythonNode):
    """

    Returns a dataframe containing the fair transformed data representation as col_name + "_fair"

    Learning fair representations is a pre-processing technique that finds a
    latent representation which encodes the data well but obfuscates information
    about protected attributes [1].
    References:
       [1] R. Zemel, Y. Wu, K. Swersky, T. Pitassi, and C. Dwork,  "Learning
       Fair Representations." International Conference on Machine Learning, 2013.
       Based on code from https://github.com/zjelveh/learning-fair-representations

    Source: https://github.com/findhr/findhrAPI/blob/main/src/findhr/fairness/modules/LFR_module/LFR.py
    """

    parameters = MyParameters()

    def configure(self, config_context: knext.ConfigurationContext, trained_model: knext.BinaryPortObjectSpec,
                  input_table_schema: knext.Schema) -> None:

        return None

    def execute(self, exec_context: knext.ExecutionContext, trained_model: knext.BinaryPortObjectSpec,
                input_table: knext.Table) -> knext.Table:

        # convert the input table to pandas dataframe
        data = input_table.to_pandas()

        # load the trained model
        fair_model = pickle.loads(trained_model)

        not_sensitive_columns = self.parameters.not_sensitive_columns
        # not_sensitive_columns.append(self.parameters.score_column)   ### TODO verifica, eliminare target_fair

        # nel training usa target, nel test non lo usa ma se lo porta dietro perchè serve per controllare quanto è accurato

        # return the transformed value for each sample
        data_transformed = fair_model.transform(data, not_sensitive_columns)

        # add the _fair columns
        data_fair_list = [data_transformed]
        fair_columns = [col + '_fair' for col in not_sensitive_columns]
        test_transformed = np.vstack(data_fair_list)
        for index, col in enumerate(fair_columns):
            data.loc[:, col] = test_transformed[:, index]


        ### riportare la statistical parity, fissato k, fatto 100 il numero di uomini nel test set,
        # quanti sono finiti nei primi k, la stessa cosa per le donne. Questi numeri dovrebbero essere uguali.
        # se avevo 70 uomini e 30 donne applicant, vorrei vedere 7 uomini e 3 donne nei primi 10 k.
        # la percentuale di uno dei due gruppi - la percentuale in tutto il test set dello stesso gruppo
        # ho fairness quando ho le stesse proporzioni tra il test set e il training set, dove k può essere un parametro
        # o qualcosa per cui si calcola da un minimo a un massimo (esempio tra 5 e 10 e per ogni k mostriamo la differenza di proporzioni)
        # per farlo devo sapere nel test quale era il contributo sensitive

        return knext.Table.from_pandas(data)