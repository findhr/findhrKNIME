from typing import Callable, List

import shap
from numpy import ndarray
from pandas import DataFrame


class ShapExplainer:
    """
    Post-hoc ranking explainer using SHAP (SHapley Additive exPlanations) to provide feature importance
    scores for a ranking model. Aggregates feature importance over the top-k relevant documents.

    Attributes:
    -----------
    background_data : ndarray
        The background data used to initialize the SHAP explainer.
    model : Callable
        The ranking model to be explained.
    feature_names : list
        The list of feature names.

    Methods:
    --------
    get_query_explanation(query_features: DataFrame, num_explanation: Any = None, normalize: bool = False) -> ndarray:
        Returns an aggregated explanation of the top-k relevant documents' feature importance.

    Source:
    -------
    This implementation uses the SHAP library's KernelExplainer and is based on:
    https://github.com/MariaHeuss/RankingShap/blob/main/approaches/pointwise_shap.py
    """

    def __init__(self, model: Callable, background_data: ndarray, feature_names: List = None):
        """
        Initializes the PostHoc_explainer with a model, background data, and feature names.
        """

        if feature_names is None:
            feature_names = []

        self.model = model
        self.background_data = background_data
        self.feature_names = feature_names

        # instantiate the SHAP explainer using KernelExplainer
        self.shap_explainer = shap.KernelExplainer(model=self.model, data=self.background_data, feature_names=self.feature_names)

    def get_query_explanation(self, query_features: DataFrame) -> ndarray:

        """
        Generates feature importance explanations for the top-k relevant documents using SHAP.

        Parameters:
        -----------
        query_features : ndarray
            The feature matrix for the query documents to be explained.

        Returns:
        --------
        ndarray
            An array of aggregated feature importance normalized to sum to 1.
        """

        # dataframe -> ndarray
        query_features = query_features.to_numpy()

        # get a matrix having per row the document number, per column the features
        explanation_vectors = self.shap_explainer.shap_values(query_features, nsamples="auto", silent=True).reshape(-1)

        return explanation_vectors
