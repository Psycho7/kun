// index.js must use ms as npm installed it into the workspace's node_modules.
const assert = require("node:assert/strict");
const path = require("node:path");

const workspace = process.cwd();
const { duration } = require(path.join(workspace, "index.js"));
assert.equal(duration(60000), "1m");
assert.equal(duration(2 * 60 * 60 * 1000), "2h");
assert.equal(duration(1500), "2s");

const ms = require.resolve("ms", { paths: [workspace] });
assert.ok(ms.startsWith(path.join(workspace, "node_modules")), ms);
const { version } = require(path.join(path.dirname(ms), "package.json"));
console.log(`PASS with ms@${version}`);
