from dataclasses import dataclass
from typing import Dict, Hashable, List, Optional, Tuple
import heapq
import math

Node = Hashable


@dataclass(frozen=True)
class TransitOption:
    """One directed line/service between two stops."""
    line_id: str
    from_stop: Node
    to_stop: Node
    in_vehicle_time: float
    headway: float


@dataclass(frozen=True)
class Edge:
    """One graph edge used by the shortest-path search."""
    from_node: Node
    to_node: Node
    weight: float
    mode: str  # "walk" or "pt"
    wait_time: float = 0.0
    in_vehicle_time: float = 0.0
    walk_time: float = 0.0


@dataclass(frozen=True)
class PathResult:
    total_time: float
    nodes: List[Node]
    edges: List[Edge]
    breakdown: Dict[str, float]


class PublicTransportRouter:
    """
    Router implementing the public-transport model from the provided text.

    Nodes can be:
      - grid cells
      - stops
      - any other preprocessed graph nodes

    The graph contains:
      - directed PT edges
      - undirected walking edges
    """

    def __init__(self, delta: float = 1.2) -> None:
        if delta < 1.0:
            raise ValueError("delta must be >= 1.0")
        self.delta = float(delta)

        self._transit_options: Dict[Tuple[Node, Node], List[TransitOption]] = {}
        self._walking_edges: List[Tuple[Node, Node, float]] = []
        self._precomputed_pt_edges: List[Tuple[Node, Node, float, float, float]] = []

    # ------------------------------------------------------------------
    # Input methods
    # ------------------------------------------------------------------
    def add_transit_option(
        self,
        line_id: str,
        from_stop: Node,
        to_stop: Node,
        in_vehicle_time: float,
        headway: float,
    ) -> None:
        """
        Add one directed public-transport option between two stops.
        """
        in_vehicle_time = float(in_vehicle_time)
        headway = float(headway)

        if in_vehicle_time <= 0:
            raise ValueError("in_vehicle_time must be > 0")
        if headway <= 0:
            raise ValueError("headway must be > 0")

        option = TransitOption(
            line_id=line_id,
            from_stop=from_stop,
            to_stop=to_stop,
            in_vehicle_time=in_vehicle_time,
            headway=headway,
        )
        self._transit_options.setdefault((from_stop, to_stop), []).append(option)

    def add_walking_edge(self, u: Node, v: Node, walk_time: float) -> None:
        """
        Add one undirected walking edge.
        """
        walk_time = float(walk_time)
        if walk_time < 0:
            raise ValueError("walk_time must be >= 0")
        self._walking_edges.append((u, v, walk_time))

    def add_precomputed_transit_edge(
        self,
        from_node: Node,
        to_node: Node,
        total_time: float,
        *,
        wait_time: float = 0.0,
        in_vehicle_time: Optional[float] = None,
    ) -> None:
        """
        Add a directed PT edge whose travel time was already precalculated
        during preprocessing.

        Useful for the 'nodes that are not on any tram line' case.
        """
        total_time = float(total_time)
        wait_time = float(wait_time)

        if total_time <= 0:
            raise ValueError("total_time must be > 0")
        if wait_time < 0:
            raise ValueError("wait_time must be >= 0")

        if in_vehicle_time is None:
            in_vehicle_time = total_time - wait_time
        in_vehicle_time = float(in_vehicle_time)

        if in_vehicle_time < 0:
            raise ValueError("in_vehicle_time must be >= 0")
        if wait_time + in_vehicle_time > total_time + 1e-12:
            raise ValueError("wait_time + in_vehicle_time cannot exceed total_time")

        self._precomputed_pt_edges.append(
            (from_node, to_node, total_time, wait_time, in_vehicle_time)
        )

    # ------------------------------------------------------------------
    # Math from the text
    # ------------------------------------------------------------------
    def attractive_lines(self, from_stop: Node, to_stop: Node) -> List[TransitOption]:
        """
        Return L_good(S1, S2), i.e. all lines whose in-vehicle time is at most
        delta times the fastest line between the same pair of stops.
        """
        options = self._transit_options.get((from_stop, to_stop), [])
        if not options:
            raise KeyError(f"No transit options for pair ({from_stop!r}, {to_stop!r})")

        t_min = min(option.in_vehicle_time for option in options)
        cutoff = self.delta * t_min
        return [option for option in options if option.in_vehicle_time <= cutoff]

    def aggregate_transit_pair(self, from_stop: Node, to_stop: Node) -> Dict[str, float]:
        """
        Aggregate all attractive lines for one directed stop pair.

        Returns:
            {
                "wait_time": ...,
                "in_vehicle_time": ...,
                "total_time": ...
            }
        """
        good = self.attractive_lines(from_stop, to_stop)
        inv_headway_sum = sum(1.0 / option.headway for option in good)

        # t_wait = 1 / (2 * sum_l 1/h_l)
        wait_time = 1.0 / (2.0 * inv_headway_sum)

        # Headway-weighted in-vehicle average
        in_vehicle_time = (
            sum((1.0 / option.headway) * option.in_vehicle_time for option in good)
            / inv_headway_sum
        )

        return {
            "wait_time": wait_time,
            "in_vehicle_time": in_vehicle_time,
            "total_time": wait_time + in_vehicle_time,
        }

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------
    def build_graph(self) -> Dict[Node, List[Edge]]:
        """
        Build a weighted directed graph with:
          - directed PT edges
          - undirected walking edges
        """
        graph: Dict[Node, List[Edge]] = {}

        def add_edge(edge: Edge) -> None:
            graph.setdefault(edge.from_node, []).append(edge)
            graph.setdefault(edge.to_node, graph.get(edge.to_node, []))

        # Undirected walking edges
        for u, v, walk_time in self._walking_edges:
            add_edge(
                Edge(
                    from_node=u,
                    to_node=v,
                    weight=walk_time,
                    mode="walk",
                    walk_time=walk_time,
                )
            )
            add_edge(
                Edge(
                    from_node=v,
                    to_node=u,
                    weight=walk_time,
                    mode="walk",
                    walk_time=walk_time,
                )
            )

        # PT edges aggregated from line-level data
        for (u, v) in self._transit_options:
            agg = self.aggregate_transit_pair(u, v)
            add_edge(
                Edge(
                    from_node=u,
                    to_node=v,
                    weight=agg["total_time"],
                    mode="pt",
                    wait_time=agg["wait_time"],
                    in_vehicle_time=agg["in_vehicle_time"],
                )
            )

        # Additional precomputed PT edges
        for u, v, total_time, wait_time, in_vehicle_time in self._precomputed_pt_edges:
            add_edge(
                Edge(
                    from_node=u,
                    to_node=v,
                    weight=total_time,
                    mode="pt",
                    wait_time=wait_time,
                    in_vehicle_time=in_vehicle_time,
                )
            )

        return graph

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------
    def _dijkstra_from(
        self,
        origin: Node,
    ) -> Tuple[Dict[Node, float], Dict[Node, Tuple[Node, Edge]]]:
        """
        Run Dijkstra once from `origin`.

        Returns
        -------
        dist:
            dist[node] = shortest travel time from origin to node
        prev:
            predecessor map for reconstructing paths
        """
        graph = self.build_graph()
        graph.setdefault(origin, [])

        dist: Dict[Node, float] = {origin: 0.0}
        prev: Dict[Node, Tuple[Node, Edge]] = {}
        pq: List[Tuple[float, Node]] = [(0.0, origin)]
        visited = set()

        while pq:
            current_dist, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)

            for edge in graph.get(u, []):
                new_dist = current_dist + edge.weight
                if new_dist < dist.get(edge.to_node, math.inf):
                    dist[edge.to_node] = new_dist
                    prev[edge.to_node] = (u, edge)
                    heapq.heappush(pq, (new_dist, edge.to_node))

        return dist, prev

    def shortest_path_tree(self, origin: Node) -> Dict[Node, PathResult]:
        """
        Return shortest paths from `origin` to all reachable nodes.
        """
        dist, prev = self._dijkstra_from(origin)

        results: Dict[Node, PathResult] = {}
        for destination, total_time in dist.items():
            nodes, edges = self._reconstruct_path(origin, destination, prev)
            results[destination] = PathResult(
                total_time=total_time,
                nodes=nodes,
                edges=edges,
                breakdown=self.decompose_path(edges),
            )
        return results

    def shortest_path(self, origin: Node, destination: Node) -> PathResult:
        """
        Return the shortest path from `origin` to one `destination`.
        Internally uses the same single-source Dijkstra result.
        """
        dist, prev = self._dijkstra_from(origin)

        if destination not in dist:
            raise ValueError(f"No path found from {origin!r} to {destination!r}")

        nodes, edges = self._reconstruct_path(origin, destination, prev)
        return PathResult(
            total_time=dist[destination],
            nodes=nodes,
            edges=edges,
            breakdown=self.decompose_path(edges),
        )

    @staticmethod
    def _reconstruct_path(
        origin: Node,
        destination: Node,
        prev: Dict[Node, Tuple[Node, Edge]],
    ) -> Tuple[List[Node], List[Edge]]:
        if origin == destination:
            return [origin], []

        nodes: List[Node] = []
        edges: List[Edge] = []

        current = destination
        while current != origin:
            parent, edge = prev[current]
            nodes.append(current)
            edges.append(edge)
            current = parent

        nodes.append(origin)
        nodes.reverse()
        edges.reverse()
        return nodes, edges

    @staticmethod
    def decompose_path(edges: List[Edge]) -> Dict[str, float]:
        """
        Break a route into the components from the text:
          - access walking time
          - egress walking time
          - transfer walking time
          - waiting time
          - in-vehicle time

        This assumes walking edges are used only for:
          - access
          - transfers
          - egress
        """
        total_walk = sum(edge.walk_time for edge in edges if edge.mode == "walk")
        total_wait = sum(edge.wait_time for edge in edges if edge.mode == "pt")
        total_in_vehicle = sum(edge.in_vehicle_time for edge in edges if edge.mode == "pt")

        pt_edges = [edge for edge in edges if edge.mode == "pt"]
        pt_links = len(pt_edges)
        transfers = max(pt_links - 1, 0)

        access_walk_time = 0.0
        egress_walk_time = 0.0
        transfer_walk_time = 0.0

        if edges:
            if edges[0].mode == "walk":
                access_walk_time = edges[0].walk_time
            if edges[-1].mode == "walk":
                egress_walk_time = edges[-1].walk_time

            for i in range(1, len(edges) - 1):
                if edges[i].mode == "walk":
                    transfer_walk_time += edges[i].walk_time

        total_time = sum(edge.weight for edge in edges)

        return {
            "total_time": total_time,
            "access_walk_time": access_walk_time,
            "egress_walk_time": egress_walk_time,
            "transfer_walk_time": transfer_walk_time,
            "walking_time_total": total_walk,
            "waiting_time_total": total_wait,
            "in_vehicle_time_total": total_in_vehicle,
            "pt_links": float(pt_links),
            "transfers": float(transfers),
        }