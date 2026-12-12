# Decision: a built-in `once` for mitt

Users of mitt repeatedly ask for a built-in `once(type, handler)`. The emitter must stay tiny, keep its public `all` Map and current `on`/`off`/`emit` behavior, and keep the TypeScript types correct, including wildcard `'*'` handlers.

Using the pinned mitt repository snapshot, recommend how to add `once`. Decide how a one-shot registration is represented (a wrapper function, a side registry, or a marker on the handler list), whether `off(type, originalHandler)` must remove it, what happens when the same handler is registered with both `on` and `once`, and how `once` behaves during an in-progress `emit`. Compare at least one viable alternative and estimate its size impact. Name the repository files or symbols that support consequential claims, and give an implementation and test plan.
