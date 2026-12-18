# AI Health Monitoring System

[**Open live demo**](https://sanjai944.github.io/demos/health/)

Use fictional inputs to explore the demo forest. Group labels are random and have no medical meaning. Inputs stay in your tab.

[Open in Google Colab](https://colab.research.google.com/github/SANJAI944/AI-Health-Monitoring-System/blob/main/AI_Health_Monitoring_System.ipynb) · [View notebook](AI_Health_Monitoring_System.ipynb)

An interactive Python classification exercise by [Sanjai T.](https://sanjai944.github.io/). The chatbot asks for one numeric value per feature, then displays the class chosen by a random forest.

**For education only.** This project demonstrates a single classification workflow. It does not monitor vital signs continuously, diagnose disease or estimate medical risk.

## Try the demo

Open the Colab notebook and run the cell. Enter fictional numbers at each prompt or type `q` to quit. The demo generates 60 fictional rows and randomly assigns groups A, B and C. Those labels have no medical meaning. The example uses age, blood pressure, glucose, cholesterol, BMI, smoking, exercise and family history as feature names.

## Run locally

Download and extract the project. From the extracted folder, run

```sh
python -m pip install -r requirements.txt
python health_monitor.py
```

## Use a practice CSV

The original notebook required a separate dataset that was unavailable. To use your own non-sensitive educational data, place `dataset.csv` in the working directory or upload it to the Colab runtime before running the cell. Include a header, finite numeric features and a final class column. Each class needs enough examples to appear in the training split.

The program reserves 20% of the rows for testing and trains a 100-tree random forest with seed 42. For a supplied CSV it reports accuracy on the held-out rows. This measurement applies only to that split.

Keep private records out of the repository and notebook outputs. The published notebook contains no saved inputs or outputs.

## Tests

Run `python -m unittest -v` to check the split, class predictions, invalid data, input retries and early exit.
