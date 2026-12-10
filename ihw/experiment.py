"""Common input for variant 7 and an independent discrete-event verification."""
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from random import Random
from statistics import fmean
import argparse
import csv
from pathlib import Path

TICKS_PER_MINUTE = 1000
HORIZON = 14 * 60 * TICKS_PER_MINUTE


@dataclass(frozen=True)
class Part:
    gap: int
    arrival: int
    kind: int
    visits: tuple[int, ...]
    final: int


def generate(seed: int) -> list[Part]:
    random = Random(seed)
    time = 0
    parts = []
    while True:
        gap = random.randint(3000, 11000)
        time += gap
        if time >= HORIZON:
            return parts
        kind = 1 if random.random() < 0.60 else 2
        visits = []
        while True:
            visits.append(random.randint(2000, 26000 if kind == 1 else 14000))
            if random.random() >= 0.08:
                break
        parts.append(Part(gap, time, kind, tuple(visits), random.randint(2000, 10000)))


def simulate(parts: list[Part], a_capacity: int) -> dict:
    capacities = [a_capacity, 1, 2]
    queues = [deque(), deque(), deque()]
    busy = [0, 0, 0]
    max_q = [0, 0, 0]
    queue_area = [0, 0, 0]
    busy_area = [0, 0, 0]
    sent = [0, 0]
    returns = [0, 0]
    residence = [[], []]
    serial = count()
    events = []
    for job, part in enumerate(parts):
        heappush(events, (part.arrival, next(serial), job, -1, 0))

    def enqueue(station, job, visit, now):
        queues[station].append((job, visit))
        dispatch(station, now)
        max_q[station] = max(max_q[station], len(queues[station]))

    def dispatch(station, now):
        while queues[station] and busy[station] < capacities[station]:
            job, visit = queues[station].popleft()
            part = parts[job]
            duration = part.final if station == 2 else part.visits[visit]
            busy[station] += 1
            heappush(events, (now + duration, next(serial), job, station, visit))

    previous = 0
    while events:
        now, _, job, station, visit = heappop(events)
        if now >= HORIZON:
            break
        for k in range(3):
            queue_area[k] += len(queues[k]) * (now - previous)
            busy_area[k] += busy[k] * (now - previous)
        previous = now
        part = parts[job]
        kind = part.kind - 1
        if station == -1:
            sent[kind] += 1
            enqueue(kind, job, 0, now)
        else:
            busy[station] -= 1
            dispatch(station, now)
            if station == 2:
                residence[kind].append(now - part.arrival)
            elif visit + 1 < len(part.visits):
                returns[kind] += 1
                enqueue(station, job, visit + 1, now)
            else:
                enqueue(2, job, 0, now)
    for k in range(3):
        queue_area[k] += len(queues[k]) * (HORIZON - previous)
        busy_area[k] += busy[k] * (HORIZON - previous)
    done = [len(c) for c in residence]
    in_system = [sent[i] - done[i] for i in range(2)]
    assert sum(in_system) == sum(busy) + sum(map(len, queues))
    mean = [fmean(c) / TICKS_PER_MINUTE if c else 0 for c in residence]
    return {
        'arrivals': sent, 'completed': done, 'unfinished': in_system,
        'mean_min': mean, 'reworks': returns, 'max_waiting': max_q,
        'mean_queue': [a / HORIZON for a in queue_area],
        'utilization': [a / (HORIZON * c) for a, c in zip(busy_area, capacities)],
    }


def write_tape(parts, path):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'arrival_tick', 'gap_tick', 'type', 'c_tick', 'ab_ticks'])
        for i, part in enumerate(parts, 1):
            writer.writerow([i, part.arrival, part.gap, part.kind, part.final,
                             ' '.join(map(str, part.visits))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--tape', type=Path, help='Optional path for the input CSV')
    args = parser.parse_args()
    tape = generate(args.seed)
    if args.tape:
        write_tape(tape, args.tape)
    for capacity in (1, 2):
        print(f'A capacity {capacity}: {simulate(tape, capacity)}')
