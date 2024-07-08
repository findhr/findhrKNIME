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
import nodes.matching
import nodes.csv2libsvm
import nodes.lambdamart
import nodes.fairness
import nodes.libsvm2csv
