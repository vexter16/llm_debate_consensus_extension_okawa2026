"""Frozen undirected communication schedules. No model answers enter selection."""
import hashlib
import json
import random

RINGS = ('ring', 'rewired')


def seed_for(*parts):
    return int(hashlib.sha256(json.dumps(parts, separators=(',', ':')).encode()).hexdigest()[:14], 16)


def ring_edges(n, seed):
    order = list(range(n))
    random.Random(seed).shuffle(order)
    edges = sorted({tuple(sorted((order[i], order[(i+1) % n]))) for i in range(n)})
    validate_edges(n, edges, degree=2)
    return [list(e) for e in edges]


def validate_edges(n, edges, degree=None):
    seen, neighbors = set(), [set() for _ in range(n)]
    for a, b in edges:
        if not (0 <= a < n and 0 <= b < n) or a == b or tuple(sorted((a,b))) in seen:
            raise ValueError('Invalid communication edge.')
        seen.add(tuple(sorted((a,b)))); neighbors[a].add(b); neighbors[b].add(a)
    if degree is not None and any(len(x) != degree for x in neighbors):
        raise ValueError('Communication graph has incorrect degree.')
    reached, todo = set(), [0]
    while todo:
        a = todo.pop()
        if a not in reached:
            reached.add(a); todo.extend(neighbors[a] - reached)
    if len(reached) != n:
        raise ValueError('Communication graph is disconnected.')


def schedule_key(task_id, repetition, protocol, round_index):
    return f'{task_id}:r{repetition}:{protocol}:t{round_index}'


def build_schedules(config, tasks):
    schedules = {}
    for task in tasks:
        for rep in range(config['repetitions']):
            for protocol in config['protocols']:
                if protocol not in RINGS:
                    continue
                for t in range(1, config['rounds']):
                    # Identical first graph for the two paired conditions. Later
                    # rewired draws are independent, and may repeat by chance.
                    draw = 1 if protocol == 'ring' else t
                    graph_seed = seed_for('ring-schedule-v1', config['seed'], task['id'], rep, draw)
                    schedules[schedule_key(task['id'], rep, protocol, t)] = ring_edges(config['agents'], graph_seed)
    return schedules


def edges_for(config, task_id, repetition, protocol, round_index):
    if round_index == 0 or protocol in ('initial', 'independent'):
        return []
    if protocol in RINGS:
        key = schedule_key(task_id, repetition, protocol, round_index)
        if key not in config.get('network_schedules', {}):
            raise ValueError('Missing frozen graph schedule. Restore the original export/configuration.')
        return config['network_schedules'][key]
    return [[a,b] for a in range(config['agents']) for b in range(a+1, config['agents'])]


def neighbors(edges, agent):
    return sorted(b if a == agent else a for a,b in edges if agent in (a,b))


def branch_order(config, task, repetition):
    protocols = config['protocols'][:]
    if config.get('branch_order') == 'counterbalanced':
        ordinal = int(task['id'].split('-')[-1]) - 1
        offset = (seed_for('branch-order', config['seed']) + ordinal*config['repetitions'] + repetition) % len(protocols)
        protocols = protocols[offset:] + protocols[:offset]
    return protocols
