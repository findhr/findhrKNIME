import knime.extension as knext


# The root category of all FINDHR KNIME categories that is displayed in the node repository
Findhr_Category = knext.category(
    path="/",
    level_id="findhr_extension",
    name="FINDHR Project Analytics",
    description="Nodes for FINDHR project analytics",
    # starting at the root folder of the extension_module parameter in the knime.yml file
    icon="icons/logo-findhr_icon.png")

# Import the python extension node files
import src.nodes.csv2libsvm
import src.nodes.fairness
import src.nodes.lambdamart
import src.nodes.libsvm2csv
import src.nodes.matching
import src.nodes.shap_explainer

