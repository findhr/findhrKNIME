"""
CSV to LambdaMART Learner | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import pickle
import numpy as np
from sklearn.datasets import load_svmlight_file
from lightgbm import LGBMRanker
from sklearn.model_selection import train_test_split

# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="ranking",
    name="Ranking Extension",
    description="",
    icon="icons/ranking_icon.png",
    after="matching"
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
    # this parameter gets disabled if check_seed is False
    split_seed = knext.IntParameter(
        label="Enter the seed",
        description="""
            Enter an integer to get output that is consistent throughout several function calls.
            """,
        min_value=0,
    ).rule(knext.OneOf(check_seed, [False]), knext.Effect.DISABLE)



    leaves_param = knext.IntParameter("Choose number of leaves",
                                      "Maximum tree leaves for base learners; default value = 31", 31, min_value=1)
    maxDepth_param = knext.IntParameter("Choose Maximum tree depth",
                                        "Maximum tree depth for base learners; default value = -1 where every value <=0 means no limits ",
                                        -1, min_value=-1)
    learningRate_param = knext.DoubleParameter("Choose learning rate", "Boosting learning rate, default value = 0.1",
                                               0.1, max_value=1.0)
    num_est = knext.IntParameter("Choose the number of boosted trees to fit", "Default value = 100", 100, )

    

    @staticmethod
    def validate(values):
        if not values['num_est']:
            raise knext.InvalidParametersError(
                "The number of boosted trees to fit must be set. Please reconfigure the node.")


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
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext,
                  input_table_schema: knext.Schema) -> knext.BinaryPortObjectSpec:
        config_context.set_warning(
            "I dati devono essere ordinati per qid.")

        return knext.BinaryPortObjectSpec(id=BINARY_PORT_ID)

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.Table:
        # convert the input table to pandas dataframe
        input_table = input_table.to_pandas()
        split_size = self.parameters.split_size/100
        split_seed = self.parameters.split_seed

        # create the index to split the dataset
        input_table = input_table.reset_index()

        # get the training and validation sets
        if split_seed >= 0:
            validation_set = input_table.sample(frac=split_size, random_state=split_seed)
        else:
            validation_set = input_table.sample(frac=split_size)

        validation_set.sort_values(by='index', inplace=True)
        training_set = input_table.merge(input_table, validation_set, indicator=True, how='outer').\
            query('_merge=="left_only"').drop('_merge', axis=1).drop('index', axis=1)
        validation_set.drop('index', axis=1, inplace=True)

        # convert the dataframe into txt data format
        training_txt = 'training.txt'
        training_set.to_csv(training_txt, sep='\t', index=False, header=False)

        # split the data in input, output and qId
        train_x, train_y, train_qid = load_svmlight_file(
            f=training_txt,
            # n_features=None,
            dtype=np.float64,
            # multilabel=False,
            zero_based='auto',
            query_id=True,
            # offset=0,
            # length=-1
        )

        # convert the dataframe into txt data format
        validation_txt = 'validation.txt'
        validation_set.to_csv(validation_txt, sep='\t', index=False, header=False)

        # split the data in input, output and qId
        valid_x, valid_y, valid_qid = load_svmlight_file(
            f=validation_txt,
            # n_features=None,
            dtype=np.float64,
            # multilabel=False,
            zero_based='auto',
            query_id=True,
            # offset=0,
            # length=-1
        )

        # get all unique qIds and the number of occurrences for each qId for both the training and validation sets
        _unique_train_qid, grouped_train_qid = np.unique(train_qid, return_counts=True)
        _unique_valid_qid, grouped_valid_qid = np.unique(valid_qid, return_counts=True)

        # create the
        ranker = LGBMRanker(
            objective="lambdarank",
            metric='ndcg',
            boosting_type="gbdt",
            n_estimators=self.num_est,
            num_leaves=self.leaves_param,
            learning_rate=self.learningRate_param,
            max_depth=self.maxDepth_param,
        )

        # fit the model
        ranker.fit(
            X=train_x,
            y=train_y,
            group=grouped_train_qid,
            eval_set=[(valid_x, valid_y)],
            eval_group=[grouped_valid_qid],
            eval_at=[1, 2, 3, 5, 10])

        return pickle.dumps(ranker)


