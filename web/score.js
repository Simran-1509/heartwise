/* Inference for the three scikit-learn pipelines exported by train.py.
   No network, global session state, dependency downloads or browser storage. */
(() => {
  "use strict";

  // UCI Cleveland column order. Bounds are the observed data range, not medical thresholds.
  const fields = [
    ["age", 29, 77], ["sex", 0, 1], ["cp", 1, 4], ["trestbps", 94, 200],
    ["chol", 126, 564], ["fbs", 0, 1], ["restecg", 0, 2], ["thalach", 71, 202],
    ["exang", 0, 1], ["oldpeak", 0, 6.2], ["slope", 1, 3], ["ca", 0, 3],
    ["thal", 3, 7]
  ];

  function validate(values) {
    if (!Array.isArray(values) || values.length !== fields.length) {
      throw new TypeError("Provide all 13 inputs in UCI column order.");
    }
    fields.forEach(([name, low, high], index) => {
      const value = values[index];
      const units = name === "oldpeak" ? 10 : 1;
      if (!Number.isFinite(value) || value < low || value > high ||
          !Number.isInteger(value * units) ||
          (name === "thal" && ![3, 6, 7].includes(value))) {
        throw new RangeError("Invalid input for " + name + ".");
      }
    });
  }

  function transform(prep, values) {
    // User inputs must be complete. Only Python training/evaluation imputes missing data.
    const x = prep.numeric.map((index, i) => (values[index] - prep.mean[i]) / prep.scale[i]);
    prep.categorical.forEach((index, i) => {
      for (const code of prep.categories[i]) x.push(Number(values[index] === code));
    });
    return x;
  }

  function forest(trees, x) {
    // sklearn casts X to float32 for tree traversal. Thresholds retain double precision.
    const sample = x.map(Math.fround);
    let sum = 0;
    for (const tree of trees) {
      let node = tree[0];
      while (node[0] !== -1) {
        const [feature, threshold, left, right] = node;
        node = tree[sample[feature] <= threshold ? left : right];
      }
      sum += node[1];
    }
    return sum / trees.length;
  }

  function rbfMargin(model, x) {
    let margin = model.intercept;
    model.support.forEach((support, i) => {
      let squaredDistance = 0;
      for (let j = 0; j < x.length; j++) squaredDistance += (x[j] - support[j]) ** 2;
      margin += model.dual[i] * Math.exp(-model.gamma * squaredDistance);
    });
    return margin;
  }

  function score(bundle, key, values) {
    validate(values);
    if (!["lr", "rf", "svm"].includes(key)) throw new RangeError("Unknown model.");
    const x = transform(bundle.preprocess, values);
    const model = bundle.models[key];
    if (key === "rf") return 100 * forest(model.trees, x);
    const margin = key === "lr"
      ? x.reduce((total, value, i) => total + value * model.coef[i], model.intercept)
      : rbfMargin(model, x);
    // For SVM this is a monotone display transformation of the decision margin.
    // None of these scores should be interpreted as a clinical probability.
    return 100 / (1 + Math.exp(-margin));
  }

  function explain(bundle, key, values) {
    const actual = score(bundle, key, values);
    return bundle.reference.map((baseline, index) => {
      const changed = values.slice();
      changed[index] = baseline;
      return actual - score(bundle, key, changed);
    });
  }

  globalThis.HeartEngine = Object.freeze({ score, explain });
})();
