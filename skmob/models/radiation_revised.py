import numpy as np
import pandas as pd
from tqdm import tqdm
import operator


class Radiation:
    """Radiation model.

    The radiation model assumes that the choice of a traveler's destination consists of
    two steps. First, each opportunity in every location is assigned a fitness
    represented by a number chosen from some distribution representing opportunity quality.
    Second, the traveler ranks all opportunities according to their distances from the origin
    and chooses the closest opportunity with a fitness higher than a threshold, which is
    another random number extracted from the fitness distribution.
    """

    def __init__(self, name="Radiation model"):
        self.name_ = name
        self._inputFile = None
        self._out_format = None

    def _get_flows(self, origin):
        """Compute outbound flows or probabilities from a single origin.

        Parameters
        ----------
        origin : int or str
            Identifier of the origin location.
        Returns
        -------
        list
            A list of [origin, destination, flow] or [origin, destination, probability].
        """

        edges = []
        probs = []

        origin_relevance = self.pop_dict.get(origin, 0.0)
        try:
            origin_outflow = self.tot_outflows.get(origin, 1)
        except AttributeError:
            origin_outflow = 1

        if origin_outflow <= 0.0:
            return edges

        list_of_destinations = self.destination_dict.get(origin, [])
        if len(list_of_destinations) == 0:
            return edges

        shortest_paths = self._network.get_shortest_paths(
            v=origin,
            to=list_of_destinations,
            weights="weight",
            mode="out",
            output="epath",
        )
        # origin, destination, path, flow
        temp_flow_matrix = pd.DataFrame(
            [(origin, list_of_destinations, shortest_paths)],
            columns=["origin", "destination", "path"],
        ).explode(["destination", "path"])

        destination_relevance = (
            temp_flow_matrix["destination"].apply(lambda x: self.pop_dict.get(x, 0.0))
        ).sum()

        total_relevance = origin_relevance + destination_relevance
        if total_relevance == 0 or total_relevance == origin_relevance:
            return edges

        normalization_factor = 1.0 / (1.0 - origin_relevance / total_relevance)

        destinations_and_weights = []
        for _, row in temp_flow_matrix.iterrows():
            destination = row["destination"]
            if len(row["path"]) == 0:
                weight = 1e20
            else:
                weight = sum(self.edge_weight_dict[edge] for edge in row["path"])
            destinations_and_weights.append((destination, weight))

        destinations_and_weights.sort(key=operator.itemgetter(1))

        sum_inside = 0.0
        for destination, _ in destinations_and_weights:
            destination_relevance = self.pop_dict.get(destination, 0.0)
            prob_origin_destination = (
                normalization_factor
                * (origin_relevance * destination_relevance)
                / (
                    (origin_relevance + sum_inside)
                    * (origin_relevance + sum_inside + destination_relevance)
                )
            )
            sum_inside += destination_relevance
            edges.append([origin, destination])
            probs.append(prob_origin_destination)

        probs = np.array(probs)

        if self._out_format == "flows":
            quantities = np.rint(origin_outflow * probs)
        elif self._out_format == "flows_sample":
            quantities = np.random.multinomial(origin_outflow, probs)
        else:
            quantities = probs

        edges = [edges[i] + [od] for i, od in enumerate(quantities)]

        return edges

    def generate(
        self,
        network,
        inputFile,
        origin_id_column="origins",
        tot_outflows_column="tot_outflow",
        relevance_column="population",
        list_of_destinations_column="list_of_destinations",
        out_format="flows",
    ):
        """Generate flows from the revised radiation model.

        Parameters
        ----------
        network : igraph.Graph
            The network graph on which shortest paths are computed.

        inputFile : pandas.DataFrame
            A table containing origin identifiers, relevance, total outflows, and
            a restricted destination set for each origin.

        origin_id_column : str, optional
            Column name containing the node identifier. Default is "origin_node_idx".

        tot_outflows_column : str, optional
            Column name containing total outflows for each origin. Default is "tot_outflow".

        relevance_column : str, optional
            Column name containing the relevance of each node. Default is "population".

        list_of_destinations_column : str, optional
            Column name containing the list of destination node identifiers for each origin.
            Default is "list_of_destinations".

        out_format : str, optional
            Output format. Valid values are "flows", "flows_sample", and "probabilities".
            Default is "flows".

        Returns
        -------
        pandas.DataFrame
            A DataFrame with columns ["origin", "destination", "flow"] containing
            the generated flows or probabilities.
        """

        if origin_id_column not in inputFile.columns:
            raise KeyError(
                "The column '%s' must be present in inputFile." % origin_id_column
            )

        if relevance_column not in inputFile.columns:
            raise KeyError(
                "The column '%s' must be present in inputFile." % relevance_column
            )

        if list_of_destinations_column not in inputFile.columns:
            raise KeyError(
                "The column '%s' must be present in inputFile."
                % list_of_destinations_column
            )

        self._network = network
        self.edge_weight_dict = {k: v["weight"] for k, v in enumerate(network.es)}
        self._out_format = out_format
        self._tile_id_column = origin_id_column
        self.pop_dict = inputFile.set_index(origin_id_column)[relevance_column].fillna(
            0.0
        )
        self.destination_dict = inputFile.set_index(origin_id_column)[
            list_of_destinations_column
        ].to_dict()

        if "flows" in out_format:
            if tot_outflows_column not in inputFile.columns:
                raise KeyError(
                    "The column %s for the 'tot_outflows' must be present in the tessellation."
                    % tot_outflows_column
                )
            self.tot_outflows = (
                inputFile.set_index(origin_id_column)[tot_outflows_column]
                .fillna(0.0)
                .to_dict()
            )

        if out_format not in ["flows", "flows_sample", "probabilities"]:
            raise ValueError(
                'Value of out_format "%s" is not valid. \nValid values: flows, flows_sample, probabilities.'
                % out_format
            )

        inputFile = inputFile.reset_index(drop=True)
        all_flows = []
        for _, row in tqdm(inputFile.iterrows(), total=len(inputFile)):
            origin = row[origin_id_column]
            flows_from_origin = self._get_flows(origin)
            if len(flows_from_origin) > 0:
                all_flows.extend(flows_from_origin)

        return self._from_matrix_to_flowdf(all_flows, inputFile)

    def _from_matrix_to_flowdf(self, all_flows, inputFile):
        """Convert a flow matrix to a pandas DataFrame.

        Parameters
        ----------
        all_flows : list
            List of [origin, destination, flow] records.

        inputFile : pandas.DataFrame
            The input table used for the simulation.

        Returns
        -------
        pandas.DataFrame
            DataFrame with columns origin, destination, and flow.
        """
        output_list = [[i, j, flow] for i, j, flow in all_flows if flow > 0.0]
        temp_df = pd.DataFrame(output_list, columns=["origin", "destination", "flow"])
        return temp_df
