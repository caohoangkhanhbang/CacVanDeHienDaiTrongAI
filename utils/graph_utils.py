import networkx as nx
from collections import defaultdict, deque
from tqdm import tqdm
import json
import os
from typing import List, Tuple, Set, Sequence

def build_graph(triples: list, directed: bool = True, add_reverse: bool = False, relation_filter: set = None):

    if directed:
        graph = nx.MultiDiGraph()
    else:
        graph = nx.MultiGraph()
    all_entities = set()
    all_relations = set()

    for (h, r, t) in triples:

        if relation_filter is not None and r.strip() not in relation_filter:
            continue
    
        graph.add_edge(h, t, relation=r.strip())
        all_relations.add(r)
        all_entities.add(h)
        all_entities.add(t)
        
        if add_reverse:
            graph.add_edge(t, h, relation=r.strip() + "_reverse")
            all_relations.add(r.strip() + "_reverse")

    return graph, list(all_entities), list(all_relations)


def bfs_all_paths(
        graph: nx.MultiDiGraph | nx.MultiGraph,
        start_node: str,
        max_hop: int, 
        target_nodes: list, 
        visit_once: bool = True):

    target_nodes_set = set(target_nodes)

    all_paths = []
    all_end_entities = []

    pos_path_indices = set()
    path_to_idx = {}

    queue = deque([(start_node, (), {start_node})])
    global_visited = set([(start_node, ())])

    while queue:
        cur_node, cur_path, path_history = queue.popleft()

        if len(cur_path) >= max_hop:
            continue
        
        edge_iter = graph.out_edges(cur_node, data=True) if graph.is_directed() else graph.edges(cur_node, data=True)
        
        for u, v, edge_data in edge_iter:
            
            neighbor = v if u == cur_node else u 
            if visit_once and neighbor in path_history:
                continue
            relation = edge_data.get('relation')
            new_path = cur_path + (relation,)

            if new_path in path_to_idx:
                path_idx = path_to_idx[new_path]
            else:
                path_idx = len(all_paths)
                path_to_idx[new_path] = path_idx
                all_paths.append(new_path)
                all_end_entities.append(set())

            all_end_entities[path_idx].add(neighbor)

            if neighbor in target_nodes_set:
                pos_path_indices.add(path_idx)
            
            if (neighbor, new_path) not in global_visited:
                global_visited.add((neighbor, new_path))
                new_history = path_history.copy()
                new_history.add(neighbor)
                queue.append((neighbor, new_path, new_history)) 
    
    return all_paths, all_end_entities, list(pos_path_indices)

def bfs_with_rule(
    graph: nx.MultiDiGraph | nx.MultiGraph,
    start_node: str,
    target_rule: Sequence[str],
    visit_once: bool = True,
) -> List[List[Tuple[str, str, str]]]:

    if start_node not in graph:
        return []

    result_paths: List[List[Tuple[str, str, str]]] = []
    queue = deque([(start_node, [], {start_node})])

    while queue:
        current_node, current_path, visited_nodes = queue.popleft()
        step = len(current_path)

        if step == len(target_rule):
            result_paths.append(current_path)
            continue

        expected_rel = target_rule[step]

        edge_iter = (
            graph.out_edges(current_node, keys=True, data=True)
            if graph.is_directed()
            else graph.edges(current_node, keys=True, data=True)
        )

        for u, v, _k, data in edge_iter:
            neighbor = v if u == current_node else u
            if visit_once and neighbor in visited_nodes:
                continue

            rel = data.get("relation")
            if rel != expected_rel:
                continue

            new_path = current_path + [(current_node, rel, neighbor)]
            new_visited = visited_nodes | {neighbor}
            queue.append((neighbor, new_path, new_visited))

    return result_paths