"""
CSV to LIBSVM | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import pandas as pd
import numpy as np

# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="ranking",
    name="Ranking Extension",
    description="",
    icon="icons/ranking_icon.png",
    after="matching"
)


#######################
#######################
#### CSV to LIBSVM ####
#######################
#######################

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

    target_column = knext.ColumnParameter(
        "Target",
        """
        Target column of the table to select. This column is usually the relevance score. 

        """,
        port_index=0,
        include_row_key=False,
        include_none_column=False)

    qid_column = knext.ColumnParameter(
        "Query Id",
        """ 
        Query Id Column. The values of this feature must be integer.
        """,
        port_index=0,
        column_filter=is_int,
        include_row_key=False,
        include_none_column=True)

    id_column = knext.ColumnParameter(
        "Id",
        """ 
        Id Column. DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION.
        """,
        port_index=0,
        include_row_key=False,
        include_none_column=True)

    bins_number = knext.IntParameter(
        "Number of bins of the target values",
        """ 
        Since RankLib algorithms necessitate a discrete score, this option allows to discretise the score according to the specified bins. 
        
        If this value is not 0, the node will discretise the target into the specified number of bins.
        """,
        default_value=0)

    @staticmethod
    def validate(values):
        if not values['target_column']:
            raise knext.InvalidParametersError(
                "The target column must be selected. Please reconfigure the node.")


@knext.node(name="CSV to LIBSVM",
            node_type=knext.NodeType.MANIPULATOR,
            icon_path="icons/libsvm_icon.png",
            category=category)
@knext.input_table(
    "Input Table",
    """
    The node works only with numerical features, but any categorical feature will be automatically handled with a label-encoder
    DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION.
    Example format of the expected input:

        ```
        [item1, item2, item3, ...]
        ```

    **Note**: The RankLib algorithms for which this format is used, take a discretised score as input. 
    """, )
@knext.output_table(
    "LIBSVM Format Output",
    """
    The output in **LIBSVM** format
    DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION DESCRIPTION.
    Example format of the expected output:

        ```
        TABLE TABLE
        ```

    """, )
class CSVtoLIBSVM(knext.PythonNode):
    """

    This node has a description

    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext, input_table_schema: knext.Schema) -> knext.Schema:
        # configure_context.flow_variables["target_columns"] = self.target_columns

        return None

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.Table:

        input_table = input_table.to_pandas()

        if self.parameters.bins_number != 0:
            input_table[self.parameters.target_column] = pd.cut(input_table[self.parameters.target_column],
                                                                bins=self.parameters.bins_number,
                                                                labels=False,
                                                                include_lowest=True)

        # get the discrete targets according to the potential specified bins
        discrete_target = input_table[self.parameters.target_column]


        # drop the target, the query id, and the id columns to get the features
        features = input_table.drop(columns=[self.parameters.target_column, self.parameters.qid_column,
                                    self.parameters.id_column])

        # construct the matrix of the features
        features = np.array(features)

        # convert the data into LIBSVM format
        libsvm_data = []
        for i in range(features.shape[0]):
            line = [f"{idx + 1}:{value}" for idx, value in enumerate(features[i])]
            line = " ".join(line)
            line = f"{discrete_target.iloc[i]}  qid: {input_table[self.parameters.qid_column].iloc[i]} kid: {input_table[self.parameters.id_column].iloc[i]} {line}\n"
            libsvm_data.append(line)
        libsvm_df = pd.DataFrame(libsvm_data, columns=['LIBSVM format'])

        return knext.Table.from_pandas(libsvm_df)
