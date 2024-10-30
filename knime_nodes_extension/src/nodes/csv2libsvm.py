"""
CSV to LIBSVM File Format | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import pandas as pd
import numpy as np

# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="ranking",
    name="Ranking Extension",
    description="Grouping of ranking nodes",
    icon="icons/logo-findhr_icon.png",
    after="matching"
)


###############################
###############################
#### CSV to LIBSVM Format ####
###############################
###############################

@knext.parameter_group(label="Node Parameter Settings")
class MyParametersList:
    """
    Settings to configure how the node should work.
    """

    # Filter numeric columns visible in the column_param
    @staticmethod
    def is_int(column):
        ktype = column.ktype == knext.int32() or column.ktype == knext.int64()
        return ktype

    # Filter numeric columns visible in the column_param
    @staticmethod
    def is_numerical(column):
        ktype = column.ktype == knext.int32() or column.ktype == knext.int64() or column.ktype == knext.double()
        return ktype

    score_column = knext.ColumnParameter(
        label="Score",
        description="""
        Score column (or relevance score) of the table. Since ranking algorithms necessitate a discrete score 
        (positive integers), if the score is not discrete, the values can be discretised according to the specified 
        number of bins.

         **Note**: The feature values have to be numerical.
        """,
        port_index=0,
        column_filter=is_numerical,
        include_row_key=False,
        include_none_column=False
    )

    qid_column = knext.ColumnParameter(
        label="Query Id",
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

    docid_column = knext.ColumnParameter(
        label="Document Id",
        description=""" 
        Document Id Column. 
        Unlike search engine data, Query IDs and Document IDs are not always needed for specific use cases. 
        However, we can treat the first column as queries and the second one as documents. 
        One search query can be associated with multiple documents. The idea is that data in the first column can interact with many data points in the second column. 
        Should there be no documents IDs in the dataset, do not select this column.

        **Note**: The feature values have to be integers. This column can be optional. 
        """,
        port_index=0,
        column_filter=is_int,
        include_row_key=False,
        include_none_column=True)

    check_bins = knext.BoolParameter(
        label="Tick to use the bins to return the labels",
        description="""
            If the score is not discrete, the values can be discretised according to the specified number of bins.

            **Note**: Assuming the score values are already discrete, the node won't discretise the score if this value is 1.
            """,
        default_value=False
    )
    bins_number = knext.IntParameter(
        label="Enter the number of bins of the score values",
        description=""" 
        The desired number of bins for value discretisation.
        """,
        default_value=1,
        min_value=1
    ).rule(knext.OneOf(check_bins, [False]), knext.Effect.DISABLE)

    @staticmethod
    def validate(values):
        if values['score_column'] is None and values['qid_column'] is None:
            raise knext.InvalidParametersError(
                "The score and the query id columns must be selected. Please reconfigure the node.")


@knext.node(name="CSV to LIBSVM File Format",
            node_type=knext.NodeType.MANIPULATOR,
            icon_path="icons/libsvm_icon.png",
            category=category)
@knext.input_table(
    "Input Table",
    """
    Input table containing the Score, the Query Id, and all the features that need to be converted in the LIBSVM File Format.
    Example format of the expected input (the order is not important):

        ```
        [Score, Query ID, Document ID (optional), feature1, feature2, feature3...]
        ```
    **Important**: Values of features are supposed to be in **numerical form** (int or float).

    **Note**: The LIBSVM algorithms for which this format is used take a discretised score as input. Thus, by setting the bins number, the node allows to convert the score into discrete values.
    """, )
@knext.output_table(
    "LIBSVM Format Output",
    """
    The output in **LIBSVM** File Format.
    Example format of the expected output:

        ```
        <line> .=. <score> qid:<qid> <feature>:<value> <feature>:<value> ... <feature>:<value> # <info>
        <score> .=. <positive integer>
        <qid> .=. <positive integer>
        <feature> .=. <positive integer>
        <value> .=. <float>
        <info> .=. <string>

        ```

    **Note**: For additional information on this format, please visit: [LIBSVM File Format](https://www.csie.ntu.edu.tw/~cjlin/libsvm/).

    """, )
class CSVtoLIBSVMFileFormat(knext.PythonNode):
    """

    This node converts a CSV file into the LIBSVM File Format for the training/testing/validation data.
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext, input_table_schema: knext.Schema) -> knext.Schema:

        return None

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.Table:

        input_table = input_table.to_pandas()

        bins = self.parameters.bins_number
        score = self.parameters.score_column
        docid = self.parameters.docid_column
        qid = self.parameters.qid_column

        if bins > 1:
            input_table[score] = pd.cut(input_table[score], bins, labels=False, include_lowest=True)

        # get the discrete scores according to the potential specified bins
        discrete_score = input_table[score]

        if docid in input_table.columns:
            # drop the score, the query id, and the id columns to get the features
            features = input_table.drop(columns=[score, qid, docid])
        else:
            # drop the score and the query id to get the features
            features = input_table.drop(columns=[score, qid])

        # construct the matrix of the features
        features = np.array(features)

        # convert the data into LIBSVM File Format
        libsvm = []

        if docid in input_table.columns:
            for i in range(features.shape[0]):
                line = [f"{idx + 1}:{float(value)}" for idx, value in enumerate(features[i])]
                line = " ".join(line)
                line = (f"{discrete_score.iloc[i]} qid:{input_table[qid].iloc[i]} "
                        f"{line} #kid:{input_table[docid].iloc[i]}")
                libsvm.append(line)
        else:
            for i in range(features.shape[0]):
                line = [f"{idx + 1}:{float(value)}" for idx, value in enumerate(features[i])]
                line = " ".join(line)
                line = f"{discrete_score.iloc[i]} qid:{input_table[qid].iloc[i]} {line}"
                libsvm.append(line)

        libsvm_format_df = pd.DataFrame(libsvm, columns=['LIBSVM File Format'])

        return knext.Table.from_pandas(libsvm_format_df)