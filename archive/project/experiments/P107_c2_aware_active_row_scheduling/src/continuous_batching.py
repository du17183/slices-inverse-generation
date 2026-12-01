"""Iteration-level admission and age-aware FCFS benchmark policy."""
from collections import deque

def claim(queue, running, room):
    all_new=[]
    for _ in range(min(room,len(queue))):
        all_new.append(queue.popleft())
    return all_new

def fifo_key(r):
    return max(r.last_iteration,r.entered_iteration-1),r.spec["candidate_id"]

def choose(running, count, iteration):
    return sorted(running,key=fifo_key)[:count]

def queue(items):
    return deque(items)

