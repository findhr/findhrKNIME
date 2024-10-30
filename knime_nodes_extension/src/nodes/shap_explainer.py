"""
SHAP Explainer for ranking models | Version: 0.1.0 | Authors: Daniela Rotelli & Andrea Iommi | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import pickle

import pandas as pd
import shap
from src.classes.shap_class import ShapExplainer
from src.utils.shap_utils import calculate_all_query_explanations

# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="explainability",
    name="Explainability Extension",
    description="Grouping of xAI nodes",
    icon="icons/logo-findhr_icon.png",
    after="ranking"
)


# Filter numeric columns visible in the column_param
def is_numerical(column):
    ktype = column.ktype == knext.int32() or column.ktype == knext.int64() or column.ktype == knext.double()
    return ktype

# Filter numeric columns visible in the column_param
def is_int(column):
    ktype = column.ktype == knext.int32() or column.ktype == knext.int64()
    return ktype


##############
##############
#### SHAP ####
##############
##############

@knext.parameter_group(label="Node Parameter Settings")
class MyParametersList:
    """
    Settings to configure how the node should work.
    """

    qid_column = knext.ColumnParameter(
        label="Column of the query Id",
        description=""" 
          Column of the query Id.
           """,
        port_index=1,
        column_filter=is_int,
        include_none_column=False
    )

    features = knext.MultiColumnParameter(
        label=" Features of the dataset",
        description="""
        List of columns representing the features to be analysed. 
        The query id, the score and the document id (if any) should be removed from this list.
        """,
        column_filter=is_numerical,
        port_index=1,
    )

    check_samples = knext.BoolParameter(
        label="Tick to use the samples to initialise the SHAP explainer",
        description="""
        Each document (row of fitness matrix) is independent to each other, so it's valid to sample randomly over the dataset.
        Using 200 background data samples could cause slower run times. Consider summarizing the background as K samples.
        """,
        default_value=False
    )

    # this parameter gets disabled if check_samples is False and enabled if True
    background_samples = knext.IntParameter(
        label="Enter the number of samples",
        description="""
        Number of background data samples to initialise the SHAP explainer. 
        """,
        default_value=2,
        min_value=2
    ).rule(knext.OneOf(check_samples, [False]), knext.Effect.DISABLE)

    # this parameter gets disabled if check_kid is False and enabled if True
    kid_column = knext.ColumnParameter(
        label="Column of the document Id",
        description=""" 
        Document Id Column to be used to select the document to explain.

        **Note** Using RowID implies starting to count from 0 despite the RowID number indicated in the RowID column. 
        Please consider to use the RowID node before to generate new ordered RowIds. 
        """,
        port_index=1,
        column_filter=is_int,
        include_row_key=True,
        include_none_column=False
    )

    # this parameter gets disabled if check_kid is False and enabled if True
    kid = knext.IntParameter(
        label="Enter the Id of the document to explain",
        description=""" 
        Document Id to be used to select the document to explain.

        """,
        default_value=0,
        min_value=0
    )

    @staticmethod
    def validate(values):
        if values['background_samples'] > len(values['features']):
            raise knext.InvalidParametersError(
                "The number of samples needs to be less than the number of documents")


# BinaryPortObjectSpecs have an ID that is used to ensure that only ports with equal ID can be connected.
BINARY_PORT_ID = '24'


@knext.node(name="SHAP Explainer",
            node_type=knext.NodeType.MANIPULATOR,
            icon_path="icons/xai_icon.png",
            category=category)
@knext.input_binary(
    name="Data Model Input",
    description="""
    Trained model.
    """,
    id=BINARY_PORT_ID
)
@knext.input_table(
    "Input Table",
    """
    Test set.
    """, )
@knext.output_table(
    "Scores",
    """
    Scores of the feature importance.

    """, )
class ShapExplain(knext.PythonNode):
    """

    Post-hoc ranking explainer that uses SHAP (SHapley Additive exPlanations) to provide feature importance scores
    or a ranking model. This node aggregates feature importance over the top-k relevant documents and uses the
    SHAP library's KernelExplainer (https://christophm.github.io/interpretable-ml-book/shapley.html#shapley)

    This implementation is based on:
    https://github.com/MariaHeuss/RankingShap/blob/main/approaches/pointwise_shap.py

    This node has two input ports, one configured as a ‘bytes-serialised port object’ to take in input the ranking
    model, and the other of type ‘table’ for the test set for which to calculate the feature importance scores.
    As output, we implemented one output port so that the node can return the scores of the feature importance to be
    visualised with a bar chart node.
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext, trained_model: knext.BinaryPortObjectSpec,
                  input_table_schema: knext.Schema) -> None:

        return None

    def execute(self, exec_context: knext.ExecutionContext, trained_model: knext.BinaryPortObjectSpec,
                input_table: knext.Table) -> knext.Table:

        # convert the input table to pandas dataframe
        data = input_table.to_pandas()

        # get the parameters
        qid_column = self.parameters.qid_column
        kid = self.parameters.kid
        kid_column = self.parameters.kid_column
        feature_names = self.parameters.features
        background_samples = self.parameters.background_samples

        # get the background data for the explainer
        background = data.copy()
        if background_samples > 1:
            background = shap.sample(data, background_samples)

        # load the model for the explainer
        model = pickle.loads(trained_model)
        # improve the performance of the model
        model = model.booster_

        # instantiate the model with a Callable, a ndarray and the list of feature names
        explainer = ShapExplainer(model=model.predict, background_data=background[feature_names].to_numpy(),
                                  feature_names=feature_names)

        # explain one single document at a time
        if kid >= 0:
            if kid_column == "<row-keys>":
                eval_data = data.iloc[[kid]]
            else:
                eval_data = data.loc[data[kid_column] == kid]
        else:
            eval_data = background

        # add the qid to the features
        qid_feature_names = [qid_column] + feature_names
        eval_data = eval_data[qid_feature_names]

        explanation = calculate_all_query_explanations(qid_column=qid_column, explainer=explainer, eval_data=eval_data)

        explanation = pd.DataFrame(explanation)
        explanation.columns = feature_names
        explanation['kId'] = str(kid)

        return knext.Table.from_pandas(explanation)
