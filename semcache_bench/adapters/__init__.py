"""One module per cache, all with the same shape (described in semcache_bench/core.py).

Each adapter stands alone (no shared helpers), so one can be read, copied or removed by itself.
Importing a module never needs its tool: the tool is imported inside make() and VERSION().
"""
