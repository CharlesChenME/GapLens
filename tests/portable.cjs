// Run with Node.js. The browser calculator has no third-party JS dependencies.
"use strict";
const assert = require("node:assert/strict");
globalThis.window = {};
require("../docs/linear.js");
require("../docs/score.js");
require("../docs/data.js");

const {
  browserScore: score,
  GAP: { models, rows },
} = window;
assert.equal(score("O6Fe2Bi2").canonical, "BiFeO3");
assert.equal(score("Ti2O4").canonical, "O2Ti");
assert.equal(score("H2OD2O").canonical, "H2O");
assert.throws(() => score("Fe0.95O"));
assert.throws(() => score("UO2"));
assert.throws(() => score("ZnO", -0.5));
const ix = models.indexOf("linear");
let max = 0;
for (const row of rows) {
  for (const v of [0, 1]) {
    const { z, canonical } = score(row[1], v ? row[2] : undefined);
    assert.equal(canonical, row[1]);
    max = Math.max(max, Math.abs(z - row[4 + v][ix]));
  }
}
assert.equal(rows.length, 1562);
assert(max < 1e-6);
console.log(
  "Checked",
  rows.length * 2,
  "test logits. Largest absolute difference",
  max,
);
