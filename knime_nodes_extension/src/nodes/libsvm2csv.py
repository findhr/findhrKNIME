"""
LIBSVM File Format to CSV | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import pandas as pd
import re

# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="ranking",
    name="Ranking Extension",
    description="Grouping of ranking nodes",
    icon="icons/logo-findhr_icon.png",
    after="matching"
)


################################
################################
#### LIBSVM File Format to CSV #
################################
################################

@knext.parameter_group(label="Node Parameter Settings")
class MyParametersList:
    """
    Settings to configure how the node should work.
    """

    # Assuming the target column and qid column are mandatory
    libsvm_column = knext.ColumnParameter(
        label="LIBSVM Column Name",
        description="Name of the target column in the output CSV."
    )

    check_docid = knext.BoolParameter(
        label="Tick if the docid is in the table",
        description="""
            Select this case to consider the docid during the conversion.
            """,
        default_value=False
    )

    @staticmethod
    def validate(values):
        if values['libsvm_column'] is None:
            raise knext.InvalidParametersError(
                "The libsvm columns must be selected. Please reconfigure the node.")


@knext.node(name="LIBSVM to CSV File Format",
            node_type=knext.NodeType.MANIPULATOR,
            icon_path="icons/libsvm_icon.png",
            category=category)
@knext.input_table(
    "LIBSVM Format Input",
    """
    The input in **LIBSVM** File Format.
    Example format of the expected input:

        ```
        <line> .=. <target> qid:<qid> <feature>:<value> <feature>:<value> ... <feature>:<value> # <info>
        <target> .=. <positive integer>
        <qid> .=. <positive integer>
        <feature> .=. <positive integer>
        <value> .=. <float>
        <info> .=. <string>

        ```

    **Note**: For additional information on this format, please visit: [LIBSVM File Format](https://www.csie.ntu.edu.tw/~cjlin/libsvm/).

    """,
)
@knext.output_table(
    "Output Table",
    """
    Output table containing the Target, the Query Id, and all the features that need to be converted in the LIBSVM File Format.
    Example format of the expected output (the order is not important):

        ```
        [Target, Query ID, Document ID (optional), feature1, feature2, feature3...]
        ```
    **Important**: Values of features are supposed to be in **numerical form** (int or float).

    **Note**: The LIBSVM algorithms for which this format is used take a discretised score as input. Thus, by setting the bins number, the node allows to convert the target into discrete values.
    """,
    )
class LIBSVMtoCSVileFormat(knext.PythonNode):
    """

    This node converts a CSV file into the LIBSVM File Format for the training/testing/validation data.
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext, input_table_schema: knext.Schema) -> knext.Schema:

        return None

    def execute(self, exec_context: knext.ExecutionContext, input_table: knext.Table) -> knext.Table:

        input_table = input_table.to_pandas()

        check_docid = self.parameters.check_docid
        data = []
        docid = ""

        for line in input_table.iloc[:, 0]:
            if check_docid:
                # Parse the LIBSVM format line
                match = re.match(r"(\d+)\s+qid:(\d+)\s+(.*?)(?:\s+#kid:(\d+))?$", line)
                if not match:
                    raise ValueError(f"Line in unexpected format: {line}")

                docid = match.group(4)

            else:
                # Parse the LIBSVM format line
                # match = re.match(r"(\d+)\s+qid:(\d+)\s+(.*?)(?:\s)?$", line)
                match = re.match(r"(\d+)\s+qid:(\d+)\s+(.*?)?$", line)
                if not match:
                    raise ValueError(f"Line in unexpected format: {line}")

            target = match.group(1)
            qid = match.group(2)
            features = match.group(3)

            # Split the features and create a dictionary
            feature_dict = {int(k): float(v) for k, v in [f.split(":") for f in features.split()]}

            # Find the maximum feature index
            max_feature_index = max(feature_dict.keys(), default=0)

            # Create a list for the row, initialize with NaNs
            row = [None] * (max_feature_index + 2)
            row[0] = target
            row[1] = qid
            for idx, value in feature_dict.items():
                row[idx + 1] = value
            if check_docid:
                row.insert(2, docid)

            data.append(row)

        # Create the DataFrame
        csv_format_df = pd.DataFrame(data)

        return knext.Table.from_pandas(csv_format_df)