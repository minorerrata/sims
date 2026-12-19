"""Checkout-queue model for Run It 10,000 Times, episode 1.

Discrete-event simulation of a supermarket with ``tills`` checkouts and four
ways of organising the queue:

- ``random``   pick a line at random and stay in it;
- ``shortest`` join the line with the fewest people (ties broken at random) and stay;
- ``jockey``   join the shortest line, and the person at the back of any line that is
               two or more people longer than a just-freed till moves across;
- ``shared``   one snake line feeding every till (first come, first served).

Arrivals are Poisson. Service times are gamma-distributed with a chosen mean and
coefficient of variation (CV), standing in for basket sizes. No LLM is involved:
every number in the episode comes from ``run.py`` output.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

import numpy as np

POLICIES = ("random", "shortest", "jockey", "shared")


@dataclass(frozen=True)
class Params:
    tills: int = 5
    mean_service: float = 2.5  # minutes per customer
    cv_service: float = 1.0  # coefficient of variation of service time
    utilisation: float = 0.9  # rho = arrival rate * mean service / tills
    duration: float = 120.0  # minutes of opening simulated per run
    warmup: float = 30.0  # customers arriving before this are excluded from stats

    @property
    def arrival_rate(self) -> float:
        return self.utilisation * self.tills / self.mean_service


@dataclass
class RunResult:
    arrival: np.ndarray
    service: np.ndarray
    start: np.ndarray
    till: np.ndarray
    events: list = field(default_factory=list)  # (time, kind, customer, till) for animation

    @property
    def wait(self) -> np.ndarray:
        return self.start - self.arrival

    def overtaken(self) -> np.ndarray:
        """True where someone who arrived later started service earlier."""
        order = np.argsort(self.arrival, kind="stable")
        starts = self.start[order]
        # latest-arriving customers seen so far: min start among those arriving after i
        suffix_min = np.minimum.accumulate(starts[::-1])[::-1]
        later_min = np.append(suffix_min[1:], np.inf)
        out = np.empty_like(starts, dtype=bool)
        out[order] = later_min < starts - 1e-12
        return out


def draw_customers(p: Params, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Poisson arrivals over the run and gamma service times."""
    n_guess = int(p.arrival_rate * p.duration * 1.5) + 50
    gaps = rng.exponential(1.0 / p.arrival_rate, n_guess)
    arrival = np.cumsum(gaps)
    while arrival[-1] < p.duration:  # pragma: no cover - extremely unlikely
        arrival = np.concatenate([arrival, arrival[-1] + np.cumsum(rng.exponential(1.0 / p.arrival_rate, n_guess))])
    arrival = arrival[arrival < p.duration]
    shape = 1.0 / p.cv_service**2
    service = rng.gamma(shape, p.mean_service / shape, arrival.size)
    return arrival, service


def simulate(
    policy: str,
    arrival: np.ndarray,
    service: np.ndarray,
    tills: int,
    rng: np.random.Generator,
    log_events: bool = False,
) -> RunResult:
    """Event-driven simulation of one opening period under ``policy``."""
    if policy not in POLICIES:
        raise ValueError(policy)
    n = arrival.size
    start = np.full(n, np.nan)
    till_of = np.full(n, -1, dtype=int)
    events: list = []

    busy: list[int | None] = [None] * tills
    lines: list[deque[int]] = [deque() for _ in range(tills)]
    shared: deque[int] = deque()
    heap: list[tuple[float, int, int, int]] = []  # (time, order, kind, payload)
    seq = 0
    ARR, DEP = 0, 1  # arrivals sort before departures only by time; ties by seq
    for i in range(n):
        heapq.heappush(heap, (arrival[i], seq, ARR, i))
        seq += 1

    def begin(t: float, cust: int, j: int) -> None:
        nonlocal seq
        busy[j] = cust
        start[cust] = t
        till_of[cust] = j
        heapq.heappush(heap, (t + service[cust], seq, DEP, j))
        seq += 1
        if log_events:
            events.append((t, "start", cust, j))

    def length(j: int) -> int:
        return len(lines[j]) + (busy[j] is not None)

    while heap:
        t, _, kind, x = heapq.heappop(heap)
        if kind == ARR:
            cust = x
            if policy == "shared":
                free = [j for j in range(tills) if busy[j] is None]
                if free and not shared:
                    begin(t, cust, int(rng.choice(free)))
                else:
                    shared.append(cust)
                    if log_events:
                        events.append((t, "join", cust, -1))
                continue
            if policy == "random":
                j = int(rng.integers(tills))
            else:
                lens = [length(k) for k in range(tills)]
                m = min(lens)
                j = int(rng.choice([k for k in range(tills) if lens[k] == m]))
            if busy[j] is None:
                begin(t, cust, j)
            else:
                lines[j].append(cust)
                if log_events:
                    events.append((t, "join", cust, j))
        else:  # departure from till x
            j = x
            if log_events:
                events.append((t, "leave", busy[j], j))
            busy[j] = None
            if policy == "shared":
                if shared:
                    begin(t, shared.popleft(), j)
                continue
            if lines[j]:
                begin(t, lines[j].popleft(), j)
            if policy == "jockey":
                moved = True
                while moved:
                    moved = False
                    for k in range(tills):
                        if k != j and lines[k] and length(k) - length(j) >= 2:
                            cust = lines[k].pop()
                            if log_events:
                                events.append((t, "switch", cust, j))
                            if busy[j] is None:
                                begin(t, cust, j)
                            else:
                                lines[j].append(cust)
                            moved = True
    return RunResult(arrival, service, start, till_of, events)


def shared_line_recursion(arrival: np.ndarray, service: np.ndarray, tills: int) -> np.ndarray:
    """Closed-form FCFS multi-server recursion (Kiefer-Wolfowitz); returns start times."""
    free = np.zeros(tills)
    start = np.empty_like(arrival)
    for i in range(arrival.size):
        j = int(np.argmin(free))
        start[i] = max(arrival[i], free[j])
        free[j] = start[i] + service[i]
    return start


def erlang_c_wait(tills: int, arrival_rate: float, mean_service: float) -> float:
    """Mean queueing delay of an M/M/c queue (Erlang C)."""
    a = arrival_rate * mean_service
    rho = a / tills
    term = 1.0
    s = 1.0
    for k in range(1, tills):
        term *= a / k
        s += term
    last = term * a / tills / (1 - rho)
    p_wait = last / (s + last)
    return p_wait * mean_service / (tills - a)
