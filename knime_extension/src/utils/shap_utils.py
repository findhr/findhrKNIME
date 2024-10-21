from typing import Any
import pandas as pd
from pandas import DataFrame
from src.classes.shap_class import ShapExplainer


def calculate_all_query_explanations(qid_column: str, explainer: ShapExplainer, eval_data: DataFrame) -> DataFrame:
    """
    Calculates feature importance explanations for each query in the evaluation data using a given post-hoc explainer.

    The function groups the evaluation data by query ID (qId), applies the explainer to each group of query features,
    and returns a DataFrame of feature importances for each query.

    Parameters:
    -----------
    explainer : PostHoc_explainer
        The post-hoc explainer used to calculate feature importance scores for each query.
    eval_data : DataFrame
        The evaluation data containing features. The first column is expected to be "qId" representing
        the query identifier, and the remaining columns are the feature values for each document.
    features_name : List[str]
        List of feature names corresponding to the feature columns in the evaluation data.

    Returns:
    --------
    DataFrame
        A DataFrame where each row represents the aggregated feature importance scores for a query.
        The columns correspond to the feature names, with any specified prefixes removed.
    """

    # Group evaluation data by query ID and apply the explainer to each query
    explanation = eval_data.groupby(qid_column).apply(
        lambda x: pd.Series(explainer.get_query_explanation(query_features=x.drop(qid_column, axis=1))))

    return explanation
