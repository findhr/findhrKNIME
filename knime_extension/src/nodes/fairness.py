"""
Learning Fair Representations | Version: 0.1.0 | Author: Daniela Rotelli | Collaborator: Andrea Iommi |
Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import numpy as np
import pickle
from src.classes.lfr_class import LearningFairRepresentation


# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="fairness",
    name="Fairness Extension",
    description="Grouping of fairness nodes",
    icon="icons/logo-findhr_icon.png",
    after="ranking"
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
        Because LFR wants a binary label over a numerical score, this threshold establishes whether an occurrence is 
        positive or negative based on its score. Positive scores are assigned when the criteria is met, while negative 
        scores when not.
        Default = 0.0. 

        """,
        min_value=0,
        max_value=1,
        default_value=0.0,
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

    tick_seed = knext.BoolParameter(
        label="Tick to use the seed for reproducibility",
        description="""
            The seed controls the data shuffle before the split is applied. 
            """,
        default_value=False
    )

    # this parameter gets disabled if tick_seed is False and enabled if True
    seed = knext.IntParameter(
        label="Enter the seed",
        description="""
            Enter an integer to get output that is consistent throughout several function calls.
            """,
        default_value=0,
        min_value=0,
    ).rule(knext.OneOf(tick_seed, [False]), knext.Effect.DISABLE)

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
    description="""
    Training set.
    """,
)
@knext.output_binary(
    name="Data Model Output",
    description="""
    Trained LFR Model.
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

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table):
        # convert the input table to pandas dataframe
        input_table = input_table.to_pandas()
        # input_table = input_table[sensitive_cols]  # if multiple sensitive columns are selected

        k = self.parameters.k
        ax = self.parameters.ax
        ay = self.parameters.ay
        az = self.parameters.az
        threshold = self.parameters.threshold
        tick_seed = self.parameters.tick_seed
        score_column = self.parameters.score_column
        sensitive_column = self.parameters.sensitive_column
        not_sensitive_columns = self.parameters.not_sensitive_columns
        # query_column = self.parameters.qid_column

        if tick_seed:
            seed = self.parameters.seed
        else:
            seed = None


        model = LearningFairRepresentation(cluster=k,
                                           weight_ax=ax,
                                           weight_ay=ay,
                                           weight_az=az,
                                           seed=seed)

        data_fair = input_table.copy()

        not_sensitive_columns = list(not_sensitive_columns)
        # not_sensitive_columns.append(score_column)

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
#### LFR TRANSFORMER ##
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
    Trained LFR model.
    """,
    id=BINARY_PORT_ID)
@knext.input_table(
    name="Input Table",
    description="""
    Test set input.
    """,
)
@knext.output_table(
    name="Data Model output",
    description="""
    Dataframe containing the fair transformed data representation.
    """
)
class LFRTransform(knext.PythonNode):
    """

    Returns a dataframe containing the fair transformed data representation as col_name + "_fair"

    Learning fair representations is a pre-processing technique that finds a
    latent representation which encodes the data well but obfuscates information
    about protected attributes [1].
    References:
       [1] R. Zemel, Y. Wu, K. Swersky, T. Pitassi, and C. Dwork, "Learning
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

        # get the parameters
        not_sensitive_columns = self.parameters.not_sensitive_columns

        # return the transformed value for each sample
        data_transformed = fair_model.transform(data, not_sensitive_columns)

        # add the _fair columns
        data_fair_list = [data_transformed]
        fair_columns = [col + '_fair' for col in not_sensitive_columns]
        test_transformed = np.vstack(data_fair_list)
        for index, col in enumerate(fair_columns):
            data.loc[:, col] = test_transformed[:, index]

        return knext.Table.from_pandas(data)
