# Decision: a capacity limit for go-cache

Services embed go-cache with long expirations and need an upper bound so the cache cannot grow without limit. The bound may be a maximum item count; byte-size accounting is optional. Existing `New`/`NewFrom` callers must keep today's unbounded behavior and API, and read-heavy workloads must not regress badly.

Using the pinned go-cache repository snapshot, recommend how to add a capacity limit. Decide the eviction policy, whether it lives in the core `cache` type, in a wrapper, or in the sharded variant, how it interacts with locking, expiration, the janitor and `OnEvicted`, and what happens to `Save`/`Load`/`Items` persistence. Compare at least one viable alternative. Name the repository files or symbols that support consequential claims, and give a staged plan with benchmarks and tests.
