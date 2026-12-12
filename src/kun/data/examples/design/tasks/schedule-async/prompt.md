# Decision: asyncio support for schedule

Users of schedule want to register coroutine functions as jobs and drive the scheduler from an asyncio event loop; today callers must wrap coroutines themselves. Existing synchronous users must see no behavior or API change, the library must keep zero runtime dependencies, and the minimum Python version declared in the snapshot stays.

Using the pinned schedule repository snapshot, recommend how to add async support. Decide whether it goes on the existing `Scheduler` (new async run methods) or a separate scheduler class, how coroutine jobs are detected and awaited, and how `CancelJob` returns, `until()` deadlines and the module-level default-scheduler functions behave for async jobs. Compare at least one viable alternative, name the repository functions that change, and give a staged implementation and test plan.
