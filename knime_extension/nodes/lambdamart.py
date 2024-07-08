"""
CSV to LambdaMART Learner | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRanker
from sklearn.metrics import ndcg_score


# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="ranking",
    name="Ranking Extension",
    description="",
    icon="icons/ranking_icon.png",
    after="fairness"
)

# Filter numeric columns visible in the column_param
def is_numerical(column):
    ktype = column.ktype == knext.int32() or column.ktype == knext.int64() or column.ktype == knext.double()
    return ktype


# Filter numeric columns visible in the column_param
def is_int(column):
    ktype = column.ktype == knext.int32() or column.ktype == knext.int64()
    return ktype


###############################
###############################
#### LambdaMART Learner ####
###############################
###############################

@knext.parameter_group(label="Node Parameter Settings")
class MyParametersList:
    """
    Settings to configure how the node should work.
    """

    score = knext.ColumnParameter(
        label="Score",
        description="""
        Relevance score of the table. 

         **Note**: The feature values need to be numerical.
        """,
        #port_index=0,
        column_filter=is_numerical,
        include_row_key=False,
        include_none_column=False
    )
    qid = knext.ColumnParameter(
        label="Query Id",
        description=""" 
        Query Id Column. 
        Unlike search engine data, Query IDs and Document IDs are not always needed for specific use cases. 
        However, we can treat the first column as queries and the second one as documents. 
        One search query can be associated with multiple documents. The idea is that data in the first column can interact with many data points in the second column. 

        **Note**: The feature values need to be integers. This column can't be None. 

        """,
        #port_index=0,
        column_filter=is_int,
        include_row_key=False,
        include_none_column=False
    )
    # docid = knext.ColumnParameter(
    #     label="Document Id",
    #     description="""
    #     Document Id Column.
    #     Unlike search engine data, Query IDs and Document IDs are not always needed for specific use cases.
    #     However, we can treat the first column as queries and the second one as documents.
    #     One search query can be associated with multiple documents. The idea is that data in the first column can interact with many data points in the second column.
    #     Should there be no documents IDs in the dataset, do not select this column.
    #
    #     **Note**: The feature values need to be integers. This column is optional.
    #     """,
    #     port_index=0,
    #     column_filter=is_int,
    #     include_row_key=False,
    #     include_none_column=True
    # )
    features = knext.MultiColumnParameter(
        label=" Features of the dataset",
        description="""
        List of columns representing the features to be analysed. 
        The query id, the score and the document id (if any) should be removed from this list.
        """,
    )
    check_bins = knext.BoolParameter(
        label="Tick to use the bins to return the labels",
        description="""
            Since LambdaMART necessitates a discrete score (positive integers), if the score is not discrete, 
            the values can be discretised according to the specified number of bins.

            **Note**: Assuming the score values are already discrete, the node won't discretise the score if 
            this value is equal to 1.
            """,
        default_value=False
    )
    bins_number = knext.IntParameter(
        label="Enter the number of bins of the score values",
        description=""" 
        Number of bins to discretise the score. 

        """,
        default_value=1,
        min_value=1
    ).rule(knext.OneOf(check_bins, [False]), knext.Effect.DISABLE)

    split_size = knext.IntParameter(
        label="Select the proportion for the validation set",
        description="Proportion for validation set split. Default value = 20",
        min_value=0,
        max_value=100,
        default_value=20
    )
    check_seed = knext.BoolParameter(
        label="Tick to use the seed for reproducibility",
        description="""
            The seed controls the data shuffle before the split is applied. 
            """,
        default_value=False
    )
    # this parameter gets disabled if check_seed is False and enabled if True
    split_seed = knext.IntParameter(
        label="Enter the seed",
        description="""
            Enter an integer to get output that is consistent throughout several function calls.
            """,
        min_value=0,
    ).rule(knext.OneOf(check_seed, [False]), knext.Effect.DISABLE)

    boosting_type = knext.StringParameter(
        label="Boosting Type Selection",
        description="""
        Select the type of boosting to use.

        GBDT = "Gradient Boosting Decision Tree";
        DART = "Dropouts meet Multiple Additive Regression Trees";
        RF = "Random Forest";
        """,
        default_value="gbdt",
        enum=["gbdt", "dart", "rf"]
    )
    importance_type = knext.StringParameter(
        label="Importance Type Selection",
        description="""
        This parameter indicated the type of feature importance to be filled.

        GAIN = Result contains total gains of splits which use the feature;
        SPLIT = Result contains numbers of times the feature is used in a model;
        """,
        default_value="gain",
        enum=["gain", "split"]
    )
    n_estimators = knext.IntParameter(
        label="Number of estimators",
        description="Number of boosted trees to fit. Default value = 100",
        min_value=1,
        default_value=100
    )
    learning_rate = knext.DoubleParameter(
        label="Enter the learning rate",
        description="Boosting learning rate; default value = 0.1",
        default_value=0.1
    )


# BinaryPortObjectSpecs have an ID that is used to ensure that only ports with equal ID can be connected.
BINARY_PORT_ID = '24'

@knext.node(name="LambdaMART Learner",
            node_type=knext.NodeType.LEARNER,
            icon_path="icons/lambda_icon.png",
            category=category)
@knext.input_table(
    name="Input Table",
    description="""
    Training set.

    **Note**: Values need to be sorted by qId and docid if present.
    """, )
@knext.output_binary(
    name="Data Model Output",
    description="""
    Trained model.

    """,
    id=BINARY_PORT_ID)
class LambdaMARTLearner(knext.PythonNode):
    """

    LambdaMART is a methodology that converts the task of ranking into a problem of paired classification or regression.
     The algorithms analyse a pair of items sequentially, determining a feasible arrangement for those items before
     establishing the final sequence for the full list.

    This node Build a gradient boosting model from the training set (X, y).
    https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext,
                  input_table_schema: knext.Schema) -> knext.BinaryPortObjectSpec:
        config_context.set_warning(
            "Warning: Before running the node, check that the data are sorted by qId and docid if present.")

        return knext.BinaryPortObjectSpec(id=BINARY_PORT_ID)

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.BinaryPortObjectSpec:
        # convert the input table to pandas dataframe
        input_table = input_table.to_pandas()

        # get the parameters
        bins = self.parameters.bins_number
        split_size = self.parameters.split_size / 100
        split_seed = self.parameters.split_seed
        qid = self.parameters.qid
        ########## docid = self.parameters.docid
        score = self.parameters.score
        features = self.parameters.features

        # get the discrete scores according to the potential specified bins
        if bins > 1:
            input_table[score] = pd.cut(input_table[score], bins, labels=False, include_lowest=True)

        train_x, validation_x, train_y, validation_y = train_test_split(input_table,
                                                                        input_table[score],
                                                                        test_size=split_size,
                                                                        random_state=split_seed,
                                                                        shuffle=False)  # qId e Kid must be sorted

        # get all unique qIds and the number of occurrences for each qId for both the training and validation sets
        grouped_train_qid = train_x.groupby(qid)[qid].count().to_numpy()
        grouped_validation_qid = validation_x.groupby(qid)[qid].count().to_numpy()

        # get the feature values
        train_x = train_x[features]
        validation_x = validation_x[features]

        # create the ranker
        ranker = LGBMRanker(
            objective="lambdarank",
            class_weight="balanced",
            boosting_type=self.parameters.boosting_type,
            importance_type=self.parameters.importance_type,
            learning_rate=self.parameters.learning_rate,
            n_estimators=self.parameters.n_estimators,
            force_row_wise=True,
            n_jobs=-1,
            #verbose=-1
        )

        # fit the model
        ranker.fit(
            X=train_x,
            y=train_y,
            eval_metric="ndcg",
            group=grouped_train_qid,
            eval_set=[(validation_x, validation_y)],
            eval_group=[grouped_validation_qid],
        )

        return pickle.dumps(ranker)


###############################
###############################
#### LambdaMART Predictor ####
###############################
###############################

@knext.parameter_group(label="Node Parameter Settings")
class MyParametersList:
    """
    Settings to configure how the node should work.
    """

    # score = knext.ColumnParameter(
    #     label="Score",
    #     description="""
    #     Relevance score of the table.
    #
    #      **Note**: The feature values need to be numerical.
    #     """,
    #     port_index=1,
    #     column_filter=is_numerical,
    #     include_row_key=False,
    #     include_none_column=False
    # )

    qid = knext.ColumnParameter(
        label="Query Id",
        description=""" 
        Query Id Column. 
        Unlike search engine data, Query IDs and Document IDs are not always needed for specific use cases. 
        However, we can treat the first column as queries and the second one as documents. 
        One search query can be associated with multiple documents. The idea is that data in the first column can interact with many data points in the second column. 

        **Note**: The feature values need to be integers. This column can't be None. 

        """,
        port_index=1,
        column_filter=is_int,
        include_row_key=False,
        include_none_column=False
    )

    docid = knext.ColumnParameter(
        label="Document Id",
        description="""
        Document Id Column.
        Unlike search engine data, Query IDs and Document IDs are not always needed for specific use cases.
        However, we can treat the first column as queries and the second one as documents.
        One search query can be associated with multiple documents. The idea is that data in the first column can interact with many data points in the second column.
        Should there be no documents IDs in the dataset, do not select this column.

        **Note**: The feature values need to be integers. This column is optional.
        """,
        port_index=1,
        column_filter=is_int,
        include_row_key=False,
        include_none_column=True
    )

    # features = knext.MultiColumnParameter(
    #     label=" Features of the dataset",
    #     description="""
    #     List of columns representing the features to be analysed.
    #     The query id, the score and the document id (if any) should be removed from this list.
    #     """,
    #     port_index=1,
    # )

    k = knext.IntParameter(
        label="Enter the number of top@k documents",
        description="""
        The number of top@k documents to be evaluated. The model evaluates the trained LGBMRanker model on the 
        validation set using the NDCG metric.
        It evaluates the top@k documents of all query separately with nDCG metric. Recommended k are 1, 2, 3, 5 and 10"
        """,
        default_value=10,
        min_value=1)


# BinaryPortObjectSpecs have an ID that is used to ensure that only ports with equal ID can be connected.
BINARY_PORT_ID = '24'


@knext.node(name="LambdaMART Predictor",
            node_type=knext.NodeType.PREDICTOR,
            icon_path="icons/lambda_icon.png",
            category=category)
@knext.input_binary(
    name="Data Model Input",
    description="""
    Trained LGBMRanker model.
    """,
    id=BINARY_PORT_ID
)
@knext.input_table(
    name="Test set input",
    description="""
    Test set.
    """,
)
@knext.output_table(
    name="NDCG score",
    description="""
    NDCG Value considering top@k documents per query separately. Closer to 0 means the top@k documents
    considered are mostly irrelevant with respect to the query, on the other hand if NDCG is closer to 1
    it means that the documents are mostly relevant to the query
    """
)
@knext.output_table(
    name="Document Score Output",
    description="All documents individual score per query"
)
# @knext.output_table(
#     name="Data output",
#     description="""
#     Trained LGBMRanker model.
#     """
# )

class LambdaMARTPredictor(knext.PythonNode):
    """

    LambdaMART is a methodology that converts the task of ranking into a problem of paired classification or regression.
     The algorithms analyse a pair of items sequentially, determining a feasible arrangement for those items before
     establishing the final sequence for the full list.

    This node evaluates the trained LGBMRanker model on the validation set using as a measure of ranking quality the
    Normalized Discounted Cumulative Gain (nDCG). The NDCG is often used to evaluate the performance of a search engine,
     recommendation, or other information retrieval system.
    https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html

    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext, trained_model: knext.BinaryPortObjectSpec,
                  input_table_schema: knext.Schema) -> None:

        return None

    def execute(self, exec_context: knext.ExecutionContext, trained_model: knext.BinaryPortObjectSpec,
                input_table: knext.Table) -> knext.Table:

        # convert the input table to pandas dataframe
        test_set = input_table.to_pandas()

        # load the trained model
        ranker = pickle.loads(trained_model)

        # get the parameters
        #score = self.parameters.score
        score = test_set.columns[-1]
        qid = self.parameters.qid
        #features = self.parameters.features
        k = self.parameters.k  # top@k documents to evaluate
        docid = self.parameters.docid

        features = list(test_set.columns)
        if docid:
            to_remove = [qid, score, docid]
        else:
            to_remove = [qid, score]
        for item in to_remove:
            features.remove(item)

        global_predict_table = pd.DataFrame()
        #global_lambdas_table = pd.DataFrame()
        ndcg_table = []

        qids = test_set[qid].unique().tolist()

        for q_id in qids:
            predict_table = pd.DataFrame()

            # select only items with the given qid
            qid_subset = test_set.loc[test_set[qid] == q_id]

            # split the data in input, output and qId
            qid_subset_x = qid_subset[features]
            qid_subset_y = qid_subset[score]
            #qid_subset_qid = qid_subset[qid]

            # return the predicted value for each sample
            qid_subset_lambdas = ranker.predict(qid_subset_x)
            predict_table['lambdas'] = qid_subset_lambdas
            ranking = np.argsort(-qid_subset_lambdas)
            predict_table = qid_subset.iloc[ranking]
            predict_table.reset_index(inplace=True, drop=True)
            predict_table['ranking'] = predict_table.index + 1

            # convert in array
            target = np.asarray([qid_subset_y], dtype=float)
            lambdas = np.asarray([qid_subset_lambdas], dtype=float)

            # evaluate the results
            ndcg = ndcg_score(y_true=target, y_score=lambdas, k=k)
            ndcg_table.append([q_id, ndcg])

            # if docid:
            #     docids = qid_subset[docid]
            #     lambdas_table = pd.concat(
            #         [qid_subset_qid.astype('int32'), pd.Series(lambdas[0]), docids.astype('int32')],
            #         axis=1)
            #     lambdas_table.columns = ['qId', 'lambda', 'docId']
            # else:
            #     lambdas_table = pd.concat([qid_subset_qid.astype('int32'), pd.Series(lambdas[0])], axis=1)
            #     lambdas_table.columns = ['qId', 'lambda']

            # lambdas_table.sort_values(by='lambda', ascending=False, inplace=True)
            # lambdas_table.reset_index(inplace=True, drop=True)
            # lambdas_table.insert(loc=1, column='ranking', value=lambdas_table.index + 1)
            # lambdas_table['ranking'] = lambdas_table['ranking'].astype('int32')
            # lambdas_table.drop(['lambda'], axis=1, inplace=True)

            global_predict_table = pd.concat([global_predict_table, predict_table], axis=0)
            #qid_subset.reset_index(drop=True, inplace=True)
            # all_table = pd.concat([qid_subset, pd.Series(subset_table['ranking']).to_frame()], axis=1)
            # values_table = pd.concat([values_table, all_table])

        global_predict_table.reset_index(drop=True, inplace=True)
        global_predict_table.drop(score, axis=1, inplace=True)
        #values_table.reset_index(drop=True, inplace=True)
        ndcg_table = pd.DataFrame(ndcg_table, columns=['qId', 'nDCG'])

        # return knext.Table.from_pandas(global_predict_table), knext.Table.from_pandas(values_table), knext.Table.from_pandas(
        #     ndcg_table)

        return knext.Table.from_pandas(ndcg_table), knext.Table.from_pandas(global_predict_table)
