"""
Matching Item List | Version: 0.1.0 | Author: Daniela Rotelli | Vendor: Università di Pisa (Italy) | FINDHR Project
"""

import knime.extension as knext
import ast

# The node’s location in the Platform’s Node Repository
category = knext.category(
    path="/findhr_extension",
    level_id="matching",
    name="Matching Extension",
    description="Nodes that match items and return a float [0,1] value.",
    icon="icons/matching_icon.png",
    after=""
)


########################
########################
## Matching Item List ##
########################
########################

@knext.parameter_group(label="Node Parameter Settings")
class MyParametersList:
    """
    Settings to configure how the node should work.
    """

    left_feature_column = knext.ColumnParameter(
        label="Left Table Column feature",
        description=
        """
        Column of the left table to select. The input must contain a **list of strings** in each row or a **N/A** value. 

        If in the original format, e.g. *pickle*, there was a list of elements, which were then converted to a 
        string in the conversion to *csv* format, the node returns the data to its original state in list format.

        **Note** The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
        values were present in the initial format, they should be represented in such a way that they can be returned 
        and read as a list, i.e. '[None]'.
        """,
        port_index=0,
        include_row_key=False,
        include_none_column=False)

    right_feature_column = knext.ColumnParameter(
        label="Right Table Column feature",
        description=
        """
        Column of the right table to select. The input must contain a **list of strings** in each row or a **N/A** value. 

        If in the original format, e.g. *pickle*, there was a list of elements, which were then converted to a 
        string in the conversion to *csv* format, the node returns the data to its original state in list format.

        **Note**: The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
        values were present in the initial format, they should be represented in such a way that they can be returned 
        and read as a list, i.e. '[None]'.
        """,
        port_index=1,
        include_row_key=False,
        include_none_column=False)

    matching_column = knext.ColumnParameter(
        label="Column to join on",
        description=
        """ 
        This value will be considered as an index level to join on. Column index must match in both tables.
        """,
        port_index=0,
        include_row_key=False,
        include_none_column=False)

    @staticmethod
    def validate(values):
        if values['left_feature_column'] != values['right_feature_column']:
            raise knext.InvalidParametersError(
                "Left and right table column names must match. Please reconfigure the node.")


@knext.node(name="Matching Item List",
            node_type=knext.NodeType.MANIPULATOR,
            icon_path="icons/matching_icon.png",
            category=category)
@knext.input_table(
    name="Left Table Column Input",
    description=
    """
    Input column containing a **list of strings** in each row.
    Example format of the expected input:

        ```
        [item1, item2, item3, ...]
        ```

    **Note**: Left and right table column names must match. 
    **Note**: If in the original format, e.g. *pickle*, there was a list of elements, which were then converted to a 
    string in the conversion to *csv* format, the node returns the data to its original state in list format.
    The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
    values were present in the initial format, they should be represented in such a way that they can be returned 
    and read as a list, i.e. '[None]'.
    """, )
@knext.input_table(
    name="Right Table Column Input",
    description=
    """
    Input column containing a **list of strings** in each row.
    Example format of the expected input:

        ```
        [item1, item2, item3, ...]
        ```

    **Note**: Left and right table column names must match. 
    **Note**: If in the original format, e.g. *pickle*, there was a list of elements, which were then converted to a 
    string in the conversion to *csv* format, the node returns the data to its original state in list format.
    The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
    values were present in the initial format, they should be represented in such a way that they can be returned 
    and read as a list, i.e. '[None]'.
    """, )
@knext.output_table(
    name="Matching Output",
    description=
    """
    The matching output as a **float value** with a value in the range [0,1]
    Example format of the expected output:

        ```
        0 or 0.23 or 0.76 or ... or 1
        ```

    """, )
class MatchingItemListFunction(knext.PythonNode):
    """

    This node matches all items of the left input table with all items of the right input table and returns a float value.
    For every element in the list of attributes, the node verifies if the list of items outlined in the left table align
    with the items listed in the right table. If there is a match, the resulting float value falls between the range of
    0 and 1. A value of 1 indicates a perfect match, whereas a value of 0 indicates no match at all.
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext, left_table_schema: knext.Schema,
                  right_table_schema: knext.Schema) -> None:
        config_context.set_warning(
            "Left and right table column features must match. "
            "The column name to join on must be the same in both tables.")

        return None

    def execute(self, exec_context: knext.ExecutionContext, left_table: knext.Table,
                right_table: knext.Table) -> knext.Table:
        left_table = left_table.to_pandas()
        right_table = right_table.to_pandas()

        left_column = self.parameters.left_feature_column
        right_column = self.parameters.right_feature_column
        matching_column = self.parameters.matching_column

        left_table[left_column] = left_table[left_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) else x)
        right_table[right_column] = right_table[right_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) else x)

        row_left = left_column + '_x'
        row_right = right_column + '_y'
        left_right_table = left_table.merge(right_table, left_on=matching_column, right_on=matching_column)
        left_right_table[row_left] = left_right_table[row_left].apply(lambda d: d if isinstance(d, list) else [])
        left_right_table[row_right] = left_right_table[row_right].apply(lambda d: d if isinstance(d, list) else [])
        left_right_table[row_left] = [len(set(a).intersection(b)) / len(b) if not isinstance(b, float)
                                                                              and len(b) != 0 else 0 for a, b in
                                      zip(left_right_table[row_left], left_right_table[row_right])]

        left_table[left_column] = left_right_table[row_left].values

        return knext.Table.from_pandas(left_table)


####################
####################
## Matching Range ##
####################
####################

@knext.parameter_group(label="Node Parameter Settings")
class MyParametersNumber:
    """
    Settings to configure how the node should work.
    """

    # Filter numeric columns visible in the column_param
    @staticmethod
    def is_numerical(column):
        ktype = column.ktype == knext.int32() or column.ktype == knext.int64() or column.ktype == knext.double()
        return ktype

    left_number_column = knext.ColumnParameter(
        label="Left Table Column feature",
        description=
        """
        Column of the left table to select. The input must contain a **number (int or float)** in each row or a **N/A** value. 

        If in the original format, e.g. *pickle*, the numerical elements of the dataset were converted to a 
        string in the conversion to *csv* format, the node returns the data to its original state in numerical format.

        **Note**: The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
        values were present in the initial format, they should be represented in such a way that they can be returned 
        and read as a number, i.e. 'None'.
        """,
        port_index=0,
        column_filter=is_numerical,
        include_row_key=False,
        include_none_column=False)

    right_range_column = knext.ColumnParameter(
        label="Right Table Column feature",
        description=
        """
        Column of the right table to select. The input must contain a **list of two numbers** in each row or a **N/A** 
        value, e.g., [24, 56].

        If in the original format, e.g. *pickle*, there was a list of items, which were then converted to a 
        string in the conversion to *csv* format, the node returns the data to its original state in list format.

        **Note**: The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
        values were present in the initial format, they should be represented in such a way that they can be returned 
        and read as a list, i.e. ['None', 'None'].
        """,
        port_index=1,
        include_row_key=False,
        include_none_column=False)

    matching_range_column = knext.ColumnParameter(
        label="Column to join on",
        description=
        """ 
        This value will be considered as an index level to join on. Column index must match in both tables.
        """,
        port_index=0,
        include_row_key=False,
        include_none_column=False)

    @staticmethod
    def validate(values):
        if values['left_number_column'] != values['right_range_column']:
            raise knext.InvalidParametersError(
                "Left and right table column names must match. Please reconfigure the node.")


@knext.node(name="Matching Range",
            node_type=knext.NodeType.MANIPULATOR,
            icon_path="icons/matching_icon.png",
            category=category)
@knext.input_table(
    name="Left Table Column Input",
    description=
    """
    Input column containing a **number** (int or float) or a **N/A** value in each row.
    Example format of the expected input:

        ```
        24 or 98.3
        ```

    **Note**: Left and right table column names must match. 
    **Note**: If in the original format, e.g. *pickle*, the numerical elements of the dataset were converted to a 
    string in the conversion to *csv* format, the node returns the data to its original state in numerical format.
    The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
    values were present in the initial format, they should be represented in such a way that they can be returned 
    and read as a number, i.e. 'None'.

    """, )
@knext.input_table(
    name="Right Table Column Input",
    description=
    """
    Input column containing a **list of two numbers** or a **N/A** value in each row.
    Example format of the expected input:

        ```
        [14, 36]
        ```

    **Note**: Left and right table column names must match. 
    **Note**: If in the original format, e.g. *pickle*, there was a list of items, which were then converted to a string 
    in the conversion to *csv* format, the node returns the data to its original state in list format.
    The conversion of literal items must result in elements of the same type. As a result, if **N/A** 
    values were present in the initial format, they should be represented in such a way that they can be returned 
    and read as a list, i.e. ['None', 'None'].

    """, )
@knext.output_table(
    name="Matching Output",
    description=
    """
    The matching output as 0 or 1
    Example format of the expected output:

        ```
        0 or 1
        ```

    """, )
class MatchingRangeFunction(knext.PythonNode):
    """

    This node determines whether the left input number falls inside the right input range and returns a *int* value.
    A value of 1 indicates a perfect match, whereas a value of 0 indicates no match at all.
    """

    range_parameters = MyParametersNumber()

    def configure(self, config_context: knext.ConfigurationContext, left_table_schema: knext.Schema,
                  right_table_schema: knext.Schema) -> None:
        config_context.set_warning(
            "Left and right table column names must match. The column name to join on must be the same in both tables.")

        return None

    def execute(self, exec_context: knext.ExecutionContext, left_table: knext.Table,
                right_table: knext.Table) -> knext.Table:
        left_table = left_table.to_pandas()
        right_table = right_table.to_pandas()

        left_column = self.range_parameters.left_number_column
        right_column = self.range_parameters.right_range_column
        matching_column = self.range_parameters.matching_range_column

        left_table[left_column] = left_table[left_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) and
                                             not isinstance(x, int) and not isinstance(x, str) else x)
        right_table[right_column] = right_table[right_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) and not isinstance(x, list) else x)

        row_left = left_column + '_x'
        row_right = right_column + '_y'
        left_right_table = left_table.merge(right_table, left_on=matching_column, right_on=matching_column)
        left_right_table[row_right] = left_right_table[row_right].apply(lambda d: d if isinstance(d, list) else [])
        left_right_table[row_left] = [1 if len(b) == 2 and b[0] <= a <= b[1] else 0 for a, b in
                                      zip(left_right_table[row_left], left_right_table[row_right])]

        left_table[left_column] = left_right_table[row_left].astype('int32').values

        return knext.Table.from_pandas(left_table)
