# MLUtils

A lightweight and practical machine learning utility library designed to help data scientists, ML engineers, and AI enthusiasts evaluate models faster and with less boilerplate.

Built for experimentation and baseline comparison, MLUtils makes it easy to:

- create simple dummy / baseline models,
- evaluate regression and classification pipelines,
- compare train/test/validation performance,
- save evaluation results for later analysis.

---

## Why MLUtils?

Machine learning projects often start with the same repetitive questions:

- Which baseline model should I compare against?
- How do my models perform on train vs test data?
- Is my model actually better than a naive baseline?

MLUtils helps answer these questions quickly, so you can focus on modeling rather than plumbing.

---

## Features

- Baseline regression models:
  - MeanModel
  - MedianModel
  - RandomModel

- Baseline classification models:
  - MajorityClassModel
  - RandomClassModel

- Regression evaluation support with metrics such as:
  - RMSE
  - R²

- Performance export to CSV for easy reporting and comparison

- A simple structure that is beginner-friendly and easy to extend

---

## Project Structure

```text
mlutils/
├── DummyModel/
│   ├── DummyModel.py
│   ├── ClassModel.py
│   ├── RegModel.py
├── Evaluator/
│   ├── Evaluator.py
│   ├── RegEvaluator.py
```

---

## Installation

Clone the repository and start using it directly from the project folder:

```bash
git clone <your-repo-url>
cd mlutils
```

Make sure you have the required dependencies installed:

```bash
pip install pandas numpy scikit-learn
```

---

## Quick Start

Here is a simple regression example:

```python
import pandas as pd
from DummyModel.RegModel import MeanModel
from Evaluator.RegEvaluator import RegEvaluator

# Example data
X_train = pd.DataFrame({"feature": [1, 2, 3, 4]})
y_train = pd.Series([2, 4, 6, 8])

X_test = pd.DataFrame({"feature": [5, 6]})
y_test = pd.Series([10, 12])

# Create evaluator
reg_evaluator = RegEvaluator(X_train, y_train, X_test, y_test)

# Evaluate a baseline model
result = reg_evaluator.evaluate(MeanModel(X_train, y_train, X_test, y_test), "Mean Baseline", metric="rmse")
print(result)

# Save evaluation results
perf_df = reg_evaluator.save_perfs()
print(perf_df)
```

---

## Evaluation Workflow

A typical workflow with MLUtils looks like this:

1. Prepare your train/test/validation data
2. Instantiate a baseline or custom model
3. Evaluate it using the evaluator
4. Compare performance metrics
5. Save the results to CSV for reporting

This is especially useful when building a benchmark before training more complex models.

---

## Supported Models

### Regression Baselines
- MeanModel: predicts the mean of the target variable
- MedianModel: predicts the median of the target variable
- RandomModel: predicts random values from the target distribution

### Classification Baselines
- MajorityClassModel: predicts the most frequent class
- RandomClassModel: predicts a random class

---

## Output

Evaluation results are stored in the following folder structure:

```text
models/
└── perfs/
```

The saved files are CSV reports containing comparison metrics for each evaluated model.

---

## Future Enhancements

The project is intentionally simple today, but it can be expanded with:

- classification evaluators,
- confusion matrix and ROC support,
- visualizations,
- cross-validation helpers,
- automated benchmarking pipelines,
- integration with scikit-learn estimators.

---

## Contributing

Contributions are welcome.

If you want to improve the library, you can:

- add new evaluators,
- support additional metrics,
- improve the API design,
- add tests and documentation.

---

## License

This project is currently maintained as an educational and experimental utility library.

---

## Goal

MLUtils aims to make the initial steps of machine learning experimentation more accessible, faster, and more enjoyable for everyone working with data.
