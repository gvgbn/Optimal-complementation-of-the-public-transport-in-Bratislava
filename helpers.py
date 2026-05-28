import numpy as np
from pyproj import Transformer
import osmnx as ox
import networkx as nx

"""
Important:
- everything works only with EPSG:4326 
"""

# -------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------
# helpful


def to_epsg(lon, lat, epsg, new_epsg):
    t = Transformer.from_crs(epsg, new_epsg, always_xy=True)
    return t.transform(lon, lat)

# -------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------
# osmnx graphs


def download_graphs():
    # download walk
    G_walk = ox.graph_from_place("Bratislava, Slovakia", network_type="walk")
    # download drive
    G_drive = ox.graph_from_place("Bratislava, Slovakia", network_type="drive")
    # save to .graphs/
    ox.save_graphml(G_walk, ".graphs/walk.graphml")
    ox.save_graphml(G_drive, ".graphs/drive.graphml")


def load_graphs():
    G_walk = ox.load_graphml(".graphs/walk.graphml")
    G_drive = ox.load_graphml(".graphs/drive.graphml")
    return G_walk, G_drive


def get_nodes(graph, coords, log=False):
    nodes = list()
    for i, (lon, lat) in enumerate(coords):
        if log: print(f"{i}/{len(coords)}")
        nodes.append(ox.distance.nearest_nodes(graph, lon, lat))
    return nodes


def travel_distance(graph, A, B):
    lon_a, lat_a = A
    lon_b, lat_b = B
    node_a = ox.distance.nearest_nodes(graph, lon_a, lat_a)
    node_b = ox.distance.nearest_nodes(graph, lon_b, lat_b)
    try:
        dist = nx.shortest_path_length(graph, node_a, node_b, weight="length")
        return dist / 1000
    except nx.NetworkXNoPath:
        return np.inf

# -------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------
# walking time


def walk_time_matrix(G_walk, coords, walking_speed=4, log=False): 
    """ OD-matrix with walking times in minutes. From coords to coords. """ 
    n = len(coords) 
    T = np.full((n, n), np.inf) 
    if log: 
        print("loading nodes") 
    nodes = get_nodes(G_walk, coords, log=log) 
    for j, node in enumerate(nodes): 
        if log: 
            print(f"processing {j}/{n-1}") 
        dist = nx.single_source_dijkstra_path_length( G_walk, node, weight="length" ) 
        for i, node in enumerate(nodes): 
            d = dist.get(node, np.inf) / 1000 # in km 
            T[i, j] = d / walking_speed * 60 # in minutes 
    return T


def walk_time_matrix_between(G_walk, coords1, coords2, walking_speed=4, log=False):
    n, m = len(coords1), len(coords2)
    T = np.full((n, m), np.inf)

    if log: print("loading 1st nodes")
    nodes1 = get_nodes(G_walk, coords1, log=log)
    if log: print("loading 2nd nodes")
    nodes2 = get_nodes(G_walk, coords2, log=log)

    for j, node in enumerate(nodes2):
        if log: print(f"processing {j}/{m-1}")
        dist = nx.single_source_dijkstra_path_length(
            G_walk,
            node,
            weight="length"
        )
        for i, node in enumerate(nodes1):
            d = dist.get(node, np.inf) / 1000 # in km 
            T[i, j] = d / walking_speed * 60 # in minutes

    return T
