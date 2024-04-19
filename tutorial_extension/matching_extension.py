"""
Matching Item List | Version: 0.1.0 | Author: Daniela Rotelli
"""

import logging
import knime.extension as knext
import ast

LOGGER = logging.getLogger(__name__)

Matching_Category = knext.category(path="/community",
                                   level_id="matching_extension",
                                   name="Matching Category",
                                   description="TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO",
                                   icon="icons/icon.png")



########################
########################
## Matching Item List ##
########################
########################

@knext.parameter_group(label="Parameter Settings")
class MyParametersList:
    left_feature_column = knext.ColumnParameter(label="Left Table Column feature",
                                                description="Column of the left table to be selected.",
                                                port_index=0,
                                                include_row_key=False,
                                                include_none_column=False)

    right_feature_column = knext.ColumnParameter(label="Right Table Column feature",
                                                 description="Column of the right table to be selected.",
                                                 port_index=1,
                                                 include_row_key=False,
                                                 include_none_column=False)

    matching_column = knext.ColumnParameter(label="Column to join on",
                                            description="Column or index level names to join on. The column name to join on must be the same in both table.",
                                            port_index=0,
                                            include_row_key=False,
                                            include_none_column=False)

    @staticmethod
    def validate(values):
        if values['left_feature_column'] != values['right_feature_column']:
            raise knext.InvalidParametersError(
                "Left and right table column features must match. Please reconfigure the node.")


@knext.node(name="Matching Item List",
            node_type=knext.NodeType.MANIPULATOR,
            icon_path="icons/puzzle.png",
            category=Matching_Category)  # The node’s location in the Platform’s Node Repository
@knext.input_table(name="Left Table Input", description="Read left table data")
@knext.input_table(name="Right Table Input", description="Read right table data")
@knext.output_table(name="Matching Output", description="The matching output as a float value")
class MatchingItemListFunction(knext.PythonNode):
    """
    This node matches all items of the first input table with all items of the second input table and return a float value.
    For every element in the list of attributes, the node verifies if the list of items outlined in table 1 align with the items listed in table 2.
    If there is a match, the resulting float value falls between the range of 0 and 1. A value of 1 indicates a perfect match, whereas a value of 0 indicates no match at all.
    """

    parameters = MyParametersList()

    def configure(self, config_context: knext.ConfigurationContext, left_table_schema: knext.Schema,
                  right_table_schema: knext.Schema) -> knext.Schema:
        config_context.set_warning(
            "Left and right table column features must match. The column name to join on must be the same in both table.")

        return None

    def execute(self, exec_context: knext.ExecutionContext, left_table: knext.Table,
                right_table: knext.Table) -> knext.Table:
        """
        Parameters:

        Returns:

        """

        left_table = left_table.to_pandas()
        right_table = right_table.to_pandas()

        left_column = self.parameters.left_feature_column
        right_column = self.parameters.right_feature_column
        matching_column = self.parameters.matching_column

        left_table[left_column] = left_table[left_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) and not isinstance(x, list) else x)
        right_table[right_column] = right_table[right_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) and not isinstance(x, list) else x)

        row_left = left_column + '_x'
        row_right = right_column + '_y'
        left_right_table = left_table.merge(right_table, left_on=matching_column, right_on=matching_column)
        left_right_table[row_left] = left_right_table[row_left].apply(lambda d: d if isinstance(d, list) else [])
        left_right_table[row_right] = left_right_table[row_right].apply(lambda d: d if isinstance(d, list) else [])
        left_right_table[row_left] = [len(set(a).intersection(b)) / len(b) if len(b) != 0 else 1 for a, b in
                                      zip(left_right_table[row_left], left_right_table[row_right])]

        left_table[left_column] = left_right_table[row_left].values

        return knext.Table.from_pandas(left_table)






####################
####################
## Matching Range ##
####################
####################

@knext.parameter_group(label="Parameter Settings")
class MyParametersNumber:

    # Filter numeric columns visible in the column_param
    @staticmethod
    def is_numeric(column):
        ktype = column.ktype == knext.int32() or column.ktype == knext.int64() or column.ktype == knext.double()
        return ktype

    left_number_column = knext.ColumnParameter(label="Left Table Column feature",
                                               description="Column of the left table to be selected.",
                                               port_index=0,
                                               column_filter=is_numeric,
                                               include_row_key=False,
                                               include_none_column=False)

    right_range_column = knext.ColumnParameter(label="Right Table Column feature",
                                               description="Column of the right table to be selected.",
                                               port_index=1,
                                               include_row_key=False,
                                               include_none_column=False)

    matching_range_column = knext.ColumnParameter(label="Column to join on",
                                                  description="Column or index level names to join on. The column name to join on must be the same in both table.",
                                                  port_index=0,
                                                  include_row_key=False,
                                                  include_none_column=False)

    @staticmethod
    def validate(values):
        if values['left_number_column'] != values['right_range_column']:
            raise knext.InvalidParametersError(
                "Left and right table column features must match. Please reconfigure the node.")


@knext.node(name="Matching Range",
            node_type=knext.NodeType.LEARNER,
            icon_path="icons/puzzle.png",
            category=Matching_Category)  # The node’s location in the Platform’s Node Repository
@knext.input_table(name="Left Table Input", description="Read left table data")
@knext.input_table(name="Right Table Input", description="Read right table data")
@knext.output_table(name="Matching Output", description="The matching output as a float value")
class MatchingRangeFunction(knext.PythonNode):
    """
    DESCRIPTION TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO TODO
    """

    range_parameters = MyParametersNumber()

    def configure(self, config_context: knext.ConfigurationContext, left_table_schema: knext.Schema,
                  right_table_schema: knext.Schema) -> knext.Schema:
        config_context.set_warning(
            "Left and right table column features must match. The column name to join on must be the same in both table.")

        return None

    def execute(self, exec_context: knext.ExecutionContext, left_table: knext.Table,
                right_table: knext.Table) -> knext.Table:
        """
         TODO TODO TODO TODO TODO TODO TODO TODO TODO
        Parameters:
            left_table:
            right_table:

        Returns:
            Int value:

        """

        left_table = left_table.to_pandas()
        right_table = right_table.to_pandas()

        left_column = self.range_parameters.left_number_column
        right_column = self.range_parameters.right_range_column
        matching_column = self.range_parameters.matching_range_column

        left_table[left_column] = left_table[left_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) and not isinstance(x, int) and not isinstance(x,
                                                                                                                    str) else x)
        right_table[right_column] = right_table[right_column].apply(
            lambda x: ast.literal_eval(x) if not isinstance(x, float) and not isinstance(x, list) else x)

        row_left = left_column + '_x'
        row_right = right_column + '_y'
        left_right_table = left_table.merge(right_table, left_on=matching_column, right_on=matching_column)
        left_right_table[row_right] = left_right_table[row_right].apply(lambda d: d if isinstance(d, list) else [])
        left_right_table[row_left] = [1 if b[0] <= a <= b[1] else 0 for a, b in
                                      zip(left_right_table[row_left], left_right_table[row_right])]

        left_table[left_column] = left_right_table[row_left].astype('int32').values

        return knext.Table.from_pandas(left_table)
