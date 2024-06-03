"""
Learning fair representations | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
import scipy.optimize as optim
import pickle

# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="fairness",
    name="Fairness Extension",
    description="",
    icon="icons/fairness_icon.png",
    after="matching"
)


#######################################
#######################################
#### LFR LEARNER ####
#######################################
#######################################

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

    qid_column = knext.ColumnParameter(
        label="Query Id Column",
        description=""" 
        Query Id Column. 
        Unlike search engine data, Query IDs and Document IDs are not always needed for specific use cases. 
        However, we can treat the first column as queries and the second one as documents. 
        One search query can be associated with multiple documents. The idea is that data in the first column can interact with many data points in the second column. 

        **Note**: The feature values have to be integers. This column can't be None. 

        """,
        port_index=0,
        column_filter=is_int,
        include_row_key=False,
        include_none_column=False)

    feature_columns = knext.MultiColumnParameter(
        label="Column names of the dataset to be transformed",
        description="""
        List of columns representing the features to be transformed. 
        The query id, the score and the document id should be removed.
        """,
    )

    threshold = knext.DoubleParameter(
        label="Threshold",
        description="""
        Score threshold for using only candidates with the score above threshold for training the pre-processing method.
        """,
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

        if len(values['feature_columns']) == 0:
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

class LFRFitTransform(knext.PythonNode):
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
        #return super().configure(config_context, *inputs)
        return knext.BinaryPortObjectSpec(id=BINARY_PORT_ID)


    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.Table:

        # convert the input table to pandas dataframe
        input_table = input_table.to_pandas()
        # input_table = input_table[sensitive_cols]  # if multiple sensitive columns are selected

        def get_x_hat_y_hat(prototypes, w, x):
            m = softmax(-cdist(x, prototypes), axis=1)
            x_hat = np.matmul(m, prototypes)
            y_hat = np.clip(
                np.matmul(m, w.reshape((-1, 1))),
                np.finfo(float).eps,
                1.0 - np.finfo(float).eps
            )
            return m, x_hat, y_hat

        def lfr_optim_objective(parameters,
                                x_unprivileged,
                                x_privileged,
                                y_unprivileged,
                                y_privileged,
                                features_dim,
                                k,
                                ax,
                                ay,
                                az):

            num_privileged, _ = x_privileged.shape

            w = parameters[:k]
            prototypes = parameters[k:].reshape((k, features_dim))

            lx = 0
            ly = 0
            lz = 0

            for x_group_unprivileged, y_group_unprivileged in zip(x_unprivileged, y_unprivileged):
                m_unprivileged, x_hat_unprivileged, y_hat_unprivileged = \
                    get_x_hat_y_hat(prototypes, w, x_group_unprivileged.reshape(1, features_dim))
                m_privileged, x_hat_privileged, y_hat_privileged = get_x_hat_y_hat(prototypes, w, x_privileged)

                y_hat = np.concatenate([y_hat_unprivileged, y_hat_privileged], axis=0)
                y = np.concatenate([y_group_unprivileged.reshape((-1, 1)), y_privileged.reshape((-1, 1))], axis=0)

                lx = lx + np.mean((x_hat_unprivileged - x_group_unprivileged) ** 2) + np.mean(
                    (x_hat_privileged - x_privileged) ** 2)
                lz = lz + np.mean(abs(np.mean(m_unprivileged, axis=0) - np.mean(m_privileged, axis=0)))
                ly = ly + (- np.mean(y * np.log(y_hat) + (1. - y) * np.log(1. - y_hat)))

            total_loss = ax * lx + ay * ly + az * lz

            return total_loss

        class LFR:
            """Learning fair representations is a pre-processing technique that finds a
            latent representation which encodes the data well but obfuscates information
            about protected attributes [2]_.
            References:
                .. [2] R. Zemel, Y. Wu, K. Swersky, T. Pitassi, and C. Dwork,  "Learning
                   Fair Representations." International Conference on Machine Learning,
                   2013.
            Based on code from https://github.com/zjelveh/learning-fair-representations
            """

            def __init__(self,
                         k,
                         ax,
                         ay,
                         az,
                         seed=None):
                """
                Args:
                    k (int, optional): Number of prototypes.
                    ax (float, optional): Input reconstruction quality term weight.
                    az (float, optional): Fairness constraint term weight.
                    ay (float, optional): Output prediction error.
                    seed (int, optional): Seed to make `predict` repeatable.
                """

                self.seed = seed

                self.k = k
                self.ax = ax
                self.ay = ay
                self.az = az

                self.w = None
                self.prototypes = None
                self.learned_model = None

            def fit(self, dataset, feature_cols, score_col, sensitive_col, max_iter=5000, max_fun=5000):
                """
                Compute the transformation parameters that leads to fair representations.

                Args:
                    dataset (BinaryLabelDataset): Dataset containing true labels.
                    feature_cols: columns names of the dataset to be transformed.
                    score_col: column name of the score.
                    sensitive_col: column name of the sensitive data.
                    max_iter (int): Maximum number of iterations.
                    max_fun (int): Maximum number of function evaluations.
                Returns:
                    LFR: Return self.
                """
                if self.seed is not None:
                    np.random.seed(self.seed)

                features_dim = len(feature_cols)
                groups = dataset[sensitive_col].unique()
                if len(groups) > 2:
                    raise "Only binary groups are supported."

                group_1 = dataset[dataset[sensitive_col] == groups[0]]
                group_2 = dataset[dataset[sensitive_col] == groups[1]]

                features_group_1 = group_1[feature_cols].values
                features_group_2 = group_2[feature_cols].values

                scores_group_1 = group_1[score_col].values
                scores_group_2 = group_2[score_col].values

                # Initialize the LFR_module optim objective parameters
                parameters_initialization = np.random.uniform(size=self.k + features_dim * self.k)
                bnd = [(0, 1)] * self.k + [(None, None)] * features_dim * self.k

                self.learned_model = \
                    optim.fmin_l_bfgs_b(lfr_optim_objective, x0=parameters_initialization, epsilon=1e-5,
                                        args=(features_group_1, features_group_2,
                                              scores_group_1, scores_group_2, features_dim, self.k, self.ax,
                                              self.ay, self.az),
                                        bounds=bnd, approx_grad=True, maxfun=max_fun,
                                        maxiter=max_iter)[0]
                self.w = self.learned_model[:self.k]
                self.prototypes = self.learned_model[self.k:].reshape((self.k, features_dim))

                return self

            def transform(self, dataset, features_cols):
                """
                Using the pre-processing fairness model it generates the fair data representation for data using
                learned model parameters.

                Args:
                    dataset (dataframe): Dataset containing features to be transformed.
                    features_cols: columns names of the dataset to be transformed
                Returns:
                    dataset (dataframe): Transformed Dataset, a dataframe containing the fair transformed data
                    representation as col_name + "_fair"
                """

                if self.seed is not None:
                    np.random.seed(self.seed)

                features = dataset[features_cols].values
                _, features_hat, labels_hat = get_x_hat_y_hat(self.prototypes, self.w, features)

                return features_hat


        k_ = self.parameters.k
        ax_ = self.parameters.ax
        ay_ = self.parameters.ay
        az_ = self.parameters.az
        threshold = self.parameters.threshold
        input_seed = self.parameters.seed
        score_column = self.parameters.score_column
        sensitive_column = self.parameters.sensitive_column
        feature_columns = self.parameters.feature_columns
        query_column = self.parameters.qid_column

        model = LFR(k=k_,
                    ax=ax_,
                    ay=ay_,
                    az=az_,
                    seed=input_seed)

        data_train_fair = input_table.copy()

        feature_columns = list(feature_columns).copy()
        feature_columns.append(score_column)

        #qids = data_train_fair[query_column].unique()

        #for qid in qids:
        data_train_fair[score_column] = data_train_fair[score_column].apply(
            lambda x: 1 if x > threshold else 0)

        # fit the model
        model.fit(dataset=data_train_fair,
                  feature_cols=feature_columns,
                  score_col=score_column,
                  sensitive_col=sensitive_column)


        # return self.column_filter.apply(input_table)   # if multiple columns are selected

        return pickle.dumps(model)  # , knext.Table.from_pandas(model)
