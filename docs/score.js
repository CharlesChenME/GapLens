"use strict";
// The two logistic models are evaluated locally from their frozen coefficients.
function browserScore(formula, gap) {
  const clean = formula.trim(),
    atoms = new Map(),
    vocab = window.LINEAR.elements;
  if (
    !clean ||
    clean.length > 120 ||
    !/^(?:[A-Z][a-z]?(?:[1-9][0-9]{0,4})?)+$/.test(clean)
  )
    throw Error(
      "Use a flat integer formula with element symbols, such as Al2O3.",
    );
  let total = 0,
    deuterium = false;
  for (const [, symbol, raw] of clean.matchAll(/([A-Z][a-z]?)([0-9]*)/g)) {
    const name = symbol === "D" ? "H" : symbol,
      n = Number(raw || 1);
    if (symbol === "D") deuterium = true;
    if (!vocab.includes(name))
      throw Error("Outside training elements: " + name);
    atoms.set(name, (atoms.get(name) || 0) + n);
    total += n;
  }
  const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
  const factor = [...atoms.values()].reduce(gcd);
  const canonical = [...atoms.keys()]
    .sort()
    .map((el) => el + (atoms.get(el) === factor ? "" : atoms.get(el) / factor))
    .join("");
  const rawGga = gap !== undefined;
  const model = window.LINEAR.models[Number(rawGga)];
  let z = model.bias;
  for (const [el, count] of atoms.entries())
    z += (model.weights[vocab.indexOf(el)] * count) / total;
  const flags = [];
  if (rawGga) {
    if (!Number.isFinite(gap) || gap < 0 || gap > 50)
      throw Error("Use a GGA gap of 0 to 50 eV.");
    if (gap > window.LINEAR.maximum)
      flags.push("Above the maximum GGA input in training.");
    z += model.weights[vocab.length] * gap;
  } else flags.push("Identical formulas receive identical scores.");
  if (deuterium) flags.push("D is mapped to H.");
  if (canonical.length > 16) flags.push("Longer formula than any in training.");
  return { canonical, z, flags };
}
window.browserScore = browserScore;
