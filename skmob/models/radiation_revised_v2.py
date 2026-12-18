import numpy as np
import pandas as pd
from tqdm import tqdm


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

    def _get_flows(self, row, adjust_rounding=True):
        """Compute outbound flows or probabilities for a single origin row.

        Parameters
        ----------
        row : pandas.Series
            A row from the input table containing origin metadata and lists of
            candidate destinations, attractions, and travel times.

        adjust_rounding : bool, optional
            If True, adjust rounded integer flows to ensure they sum exactly to
            the origin's total outflow. Default is True.

        Returns
        -------
        list
            A list of [origin, destination, flow] records.
        """
        origin = row[self._origin_id]
        origin_outflow = row[self._outflow]
        origin_relevance = row[self._origin_relevance]

        dest_nodes = row[self._destinations]
        dest_relevances = row[self._destination_relevance]
        travel_times = row[self._weight]

        if pd.isna(origin) or pd.isna(origin_outflow) or pd.isna(origin_relevance):
            return []

        origin_outflow = int(origin_outflow)
        origin_relevance = float(origin_relevance)

        items = [
            (dest, float(relevance), float(time))
            for dest, relevance, time in zip(dest_nodes, dest_relevances, travel_times)
            if pd.notna(dest) and pd.notna(relevance) and pd.notna(time)
        ]

        if origin_outflow <= 0 or origin_relevance <= 0 or len(items) == 0:
            return []

        items.sort(key=lambda x: x[2])

        total_relevance = origin_relevance + sum(r for _, r, _ in items)
        if total_relevance <= 0 or total_relevance == origin_relevance:
            return []

        normalization_factor = 1.0 / (1.0 - origin_relevance / total_relevance)

        edges = []
        probs = []
        sum_inside = 0.0

        for destination, destination_relevance, _ in items:
            prob = (
                normalization_factor
                * (origin_relevance * destination_relevance)
                / (
                    (origin_relevance + sum_inside)
                    * (origin_relevance + sum_inside + destination_relevance)
                )
            )
            sum_inside += destination_relevance
            edges.append([origin, destination])
            probs.append(prob)

        probs = np.asarray(probs, dtype=float)

        total_prob = probs.sum()
        if total_prob <= 0:
            return []

        probs = probs / total_prob

        if self._out_format == "flows":
            quantities = np.rint(origin_outflow * probs).astype(int)
            if adjust_rounding:
                diff = origin_outflow - quantities.sum()
                if diff != 0:
                    quantities[np.argmax(probs)] += diff
        elif self._out_format == "flows_sample":
            quantities = np.random.multinomial(origin_outflow, probs)
        else:
            quantities = probs

        if self._out_format == "probabilities":
            return [edge + [float(q)] for edge, q in zip(edges, quantities)]

        return [edge + [int(q)] for edge, q in zip(edges, quantities)]

    def generate(
        self,
        inputFile,
        origin_id_column: str = "source",
        outflow_column: str = "productions",
        origin_relevance_column: str = "attractions",
        destination_id_column: str = "target_nodes",
        destination_relevance_column: str = "target_attractions",
        weight_column: str = "travel_times_sec",
        out_format: str = "flows",
    ):
        """Generate origin-destination flows from precomputed travel-time data.

        Parameters
        ----------
        inputFile : pandas.DataFrame
            Input table with one row per origin. Each row must include the origin id,
            origin outflow, origin relevance, a list of destination ids, a list of
            destination relevances, and a list of travel times.

        origin_id_column : str, optional
            Column name for the origin identifier. Default is "source".

        outflow_column : str, optional
            Column name for the origin's total outflow. Default is "productions".

        origin_relevance_column : str, optional
            Column name for the origin's relevance. Default is "attractions".

        destination_id_column : str, optional
            Column name for the list of candidate destination ids. Default is "target_nodes".

        destination_relevance_column : str, optional
            Column name for the list of destination relevances. Default is "target_attractions".

        weight_column : str, optional
            Column name for the list of travel times corresponding to destinations.
            Default is "travel_times_sec".

        out_format : str, optional
            Output format. Valid values are "flows", "flows_sample", and "probabilities".
            Default is "flows".

        Returns
        -------
        pandas.DataFrame
            A DataFrame with columns ["origin", "destination", "flow"] containing
            the generated values.
        """
        self._origin_id = origin_id_column
        self._outflow = outflow_column
        self._origin_relevance = origin_relevance_column
        self._destinations = destination_id_column
        self._destination_relevance = destination_relevance_column
        self._weight = weight_column
        self._out_format = out_format

        required_columns = [
            self._origin_id,
            self._outflow,
            self._origin_relevance,
            self._destinations,
            self._destination_relevance,
            self._weight,
        ]
        missing = [c for c in required_columns if c not in inputFile.columns]
        if missing:
            raise KeyError(
                "The following required columns are missing from inputFile: %s"
                % missing
            )

        if out_format not in ["flows", "flows_sample", "probabilities"]:
            raise ValueError(
                'Value of out_format "%s" is not valid. Valid values: flows, flows_sample, probabilities.'
                % out_format
            )

        inputFile = inputFile.reset_index(drop=True)
        all_flows = []
        for _, row in tqdm(inputFile.iterrows(), total=len(inputFile)):
            flows_from_origin = self._get_flows(row)
            if len(flows_from_origin) > 0:
                all_flows.extend(flows_from_origin)

        return self._from_matrix_to_flowdf(all_flows)

    def _from_matrix_to_flowdf(self, all_flows):
        """Convert a flow matrix to a pandas DataFrame.

        Parameters
        ----------
        all_flows : list
            List of [origin, destination, flow] records.

        Returns
        -------
        pandas.DataFrame
            DataFrame with columns origin, destination, and flow.
        """
        output_list = [[i, j, flow] for i, j, flow in all_flows if flow > 0.0]
        temp_df = pd.DataFrame(output_list, columns=["origin", "destination", "flow"])
        return temp_df
