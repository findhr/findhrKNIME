"""
CSV to LambdaMART Learner | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import pickle
import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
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

    split_size = knext.IntParameter(
        label="Select the proportion for the validation set",
        description="Proportions for validation set split. Default value = 20",
        min_value=1,
        max_value=100,
        default_value=20)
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
        This parameter indicated the type of feature importance to be filled into feature_importances.

        GAIN = Result contains total gains of splits which use the feature;
        SPLIT = Result contains numbers of times the feature is used in a model;
        """,
        default_value="gain",
        enum=["gain", "split"]
    )

    n_estimators = knext.IntParameter(
        label="Number of estimators",
        description="Number of boosted trees to fit. Default value = 10",
        min_value=1,
        default_value=100)

    learning_rate = knext.DoubleParameter(
        label="Enter the learning rate",
        description="Boosting learning rate; default value = 0.1",
        default_value=0.1)


# BinaryPortObjectSpecs have an ID that is used to ensure that only ports with equal ID can be connected.
BINARY_PORT_ID = '24'


@knext.node(name="LambdaMART Learner",
            node_type=knext.NodeType.LEARNER,
            icon_path="icons/lambda_icon.png",
            category=category)
@knext.input_table(
    name="Input Table",
    description=
    """
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    LightGBM doesn't require RankLib File format to work, ma qui lo usiamo.

    qui va detto che devono essere ordinati per qid
    """, )
@knext.output_binary(
    name="Data Model Output",
    description=
    """
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """,
    id=BINARY_PORT_ID)
class LambdaMARTLearner(knext.PythonNode):
    """

    TODOTODOTODOTODOTODOTODOTODOTODOTODO

    https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext,
                  input_table_schema: knext.Schema) -> knext.BinaryPortObjectSpec:
        config_context.set_warning(
            "Warning: Before running the node, check that the data are sorted by qId.")

        return knext.BinaryPortObjectSpec(id=BINARY_PORT_ID)

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.BinaryPortObjectSpec:
        # convert the input table to pandas dataframe
        input_table = input_table.to_pandas()

        split_size = self.parameters.split_size / 100
        split_seed = self.parameters.split_seed

        # get the training and validation sets
        if split_seed >= 0:
            validation_set = input_table.sample(frac=split_size, random_state=split_seed)
        else:
            validation_set = input_table.sample(frac=split_size)

        # sort the sample data according to the index (as qId)
        validation_set.sort_index()
        # intersect to get the training set
        training_set = pd.merge(input_table, validation_set, indicator=True, how='outer').query(
            '_merge=="left_only"').drop(
            '_merge', axis=1)

        # convert the training set into txt data format
        training_txt = 'training.txt'
        training_set.to_csv(training_txt, sep='\t', index=False, header=False)

        # split the data in input, output and qId
        train_x, train_y, train_qid = load_svmlight_file(
            f=training_txt,
            dtype=np.float64,
            zero_based='auto',
            query_id=True,
        )

        # convert the validation set into txt data format
        validation_txt = 'validation.txt'
        validation_set.to_csv(validation_txt, sep='\t', index=False, header=False)

        # split the data in input, output and qId
        validation_x, validation_y, validation_qid = load_svmlight_file(
            f=validation_txt,
            dtype=np.float64,
            zero_based='auto',
            query_id=True,
        )

        # get all unique qIds and the number of occurrences for each qId for both the training and validation sets
        _unique_train_qid, grouped_train_qid = np.unique(train_qid, return_counts=True)
        _unique_validation_qid, grouped_validation_qid = np.unique(validation_qid, return_counts=True)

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
            verbose=-1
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

    k = knext.IntParameter(
        label="Enter the number of top@k documents",
        description="""
        TODOTODOTODOTODO

        The top@k documents 
        Evaluates the trained LGBMRanker model on the validation set using the NDCG metric.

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
    description=
    """
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """,
    id=BINARY_PORT_ID
)
@knext.input_table(
    name="Test set input",
    description="""
    TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """,
)
@knext.output_table(
    name="Document Score Output",
    description="All documents individual score per query"
)
@knext.output_table(
    name="Data output",
    description="""
        TODOTODOTODOTODOTODOTODOTODOTODOTODO
    """
)
@knext.output_table(
    name="NDCG score",
    description="""
    NDCG Value considering top@k documents per query separately. Closer to 0 means the top@k documents 
    considered are mostly irrelevant with respect to the query, on the other hand if NDCG is closer to 1
    it means that the documents are mostly relevant to the query
    """
)
class LambdaMARTPredictor(knext.PythonNode):
    """

    TODOTODOTODOTODOTODOTODOTODOTODOTODO

    Evaluates the trained LGBMRanker model on the validation set using nDCG.

        Parameters:
         * model (LGBMRanker): Trained LGBMRanker model.
         * df_x (DataFrame): Features of the validation set.
         * df_y (DataFrame): Target of the validation set.

    Normalized Discounted Cumulative Gain (NDCG) is a measure of ranking quality.
    The NDCG is often used to evaluate the performance of a search engine, recommendation, or other information retrieval system.

    return a Dictionary containing nDCG scores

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

        # top@k documents to evaluate
        k = self.parameters.k

        # get the qids
        qids = []
        for item in test_set.values:
            qids.append(int(str(item).split("qid:")[1].split(" ")[0]))
        qids = list(set(qids))

        predict_table = pd.DataFrame()
        values_table = pd.DataFrame()
        ndcg_table = []

        for qid in qids:
            # select only items with the given qid
            qid_subset = test_set.loc[test_set[test_set.columns[0]].str.contains(rf'qid:{qid}\b')]

            # convert the qid_subset into txt data format
            qid_subset_txt = 'qid_subset.txt'
            qid_subset.to_csv(qid_subset_txt, sep='\t', index=False, header=False)

            # split the data in input, output and qId
            qid_subset_x, qid_subset_y, qid_subset_qid = load_svmlight_file(
                f=qid_subset_txt,
                dtype=np.float64,
                zero_based='auto',
                query_id=True,
            )

            # return the predicted value for each sample
            qid_subset_lambdas = ranker.predict(qid_subset_x)

            # convert in array
            target = np.asarray([qid_subset_y], dtype=float)
            lambdas = np.asarray([qid_subset_lambdas], dtype=float)

            # evaluate the results
            ndcg = ndcg_score(y_true=target, y_score=lambdas, k=k)
            ndcg_table.append([qid, ndcg])

            # get the document ids
            if "kid:" in qid_subset.iloc[0][0]:
                kids = []
                for item in qid_subset.values:
                    kid = str(item).split("#kid:")[1].split("'")[0]
                    # kids.append(f"kId:{kid}")
                    kids.append(kid)
                subset_table = pd.concat([pd.Series(qid_subset_qid).astype('int32'), pd.Series(lambdas[0]), pd.Series(kids).astype('int32')], axis=1)
                subset_table.columns = ['qId', 'lambda', 'kId']
            else:
                subset_table = pd.concat([pd.Series(qid_subset_qid).astype('int32'), pd.Series(lambdas[0])], axis=1)
                subset_table.columns = ['qId', 'lambda']

            subset_table.sort_values(by='lambda', ascending=False, inplace=True)
            subset_table.reset_index(inplace=True, drop=True)
            subset_table.insert(loc=1, column='ranking', value=subset_table.index + 1)
            subset_table['ranking'] = subset_table['ranking'].astype('int32')
            subset_table.drop(['lambda'], axis=1, inplace=True)
            predict_table = pd.concat([predict_table, subset_table], axis=0)
            qid_subset.reset_index(drop=True, inplace=True)
            all_table = pd.concat([qid_subset, pd.Series(subset_table['ranking']).to_frame()], axis=1)
            values_table = pd.concat([values_table, all_table])

        predict_table.reset_index(drop=True, inplace=True)
        values_table.reset_index(drop=True, inplace=True)
        ndcg_table = pd.DataFrame(ndcg_table, columns=['qId', 'ndcg'])

        return knext.Table.from_pandas(predict_table), knext.Table.from_pandas(values_table), knext.Table.from_pandas(ndcg_table)