# Graduate Salary Category Prediction Using Machine Learning

## Project Overview

This project applies supervised Machine Learning techniques to analyze graduate employment data and predict salary categories based on academic major and employment-related information.

The main objective is to investigate the relationship between university majors, employment statistics, and graduate salary levels by developing classification models that categorize salaries into three groups: Low, Medium, and High.

The project also includes a graphical user interface (GUI) that allows users to enter graduate-related information and receive a predicted salary category.

## Dataset

The project uses the **Recent College Graduates Dataset** (`recent-grads.csv`).

The dataset contains information about university graduates, including:

- College majors and major categories.
- Total number of graduates.
- Employment and unemployment statistics.
- Median salaries.
- Full-time and part-time employment.
- College-related and non-college-related jobs.

## Methodology

The project follows a supervised Machine Learning classification approach.

The main steps include:

1. Loading and exploring the dataset.
2. Performing data analysis and visualization.
3. Creating salary categories based on median salary values.
4. Selecting relevant input features.
5. Splitting the dataset into training and testing sets.
6. Encoding categorical variables using One-Hot Encoding.
7. Handling missing numerical values using mean imputation.
8. Applying feature scaling using StandardScaler.
9. Training and evaluating multiple classification models.
10. Comparing model performance across different experiments.

### Salary Categorization

The target variable, `Salary_Category`, is created using the `Median` salary column.

The salary categories are defined as follows:

- **Low:** Salary less than or equal to $33,000.
- **Medium:** Salary between $33,001 and $45,000.
- **High:** Salary greater than $45,000.

The `Median` column is excluded from the input features to avoid target leakage.

## Machine Learning Algorithms

Five classification algorithms are implemented and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Naive Bayes (GaussianNB)

## Experiments

Two experiments are conducted to investigate the effect of including the specific university major as an input feature.

**Experiment 1: Including Major**

Uses the major name, major category, and employment-related numerical features.

**Experiment 2: Without Major**

Uses the major category and employment-related numerical features, without including the specific major name.

The performance of both experiments is compared to examine how the inclusion of the major name affects classification results.

## Model Evaluation

The models are evaluated using the following classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

A final comparison is also performed between the two experiments using Accuracy and F1-Score.

## Final Model

The Random Forest classifier from the second experiment (Without Major) is selected as the final model and used in the prediction interface.

## Graphical User Interface (GUI)

The project includes a desktop application developed using Python's Tkinter library.

Users can enter graduate employment information, select a major category, and receive:

- Predicted Salary Category (Low, Medium, or High).
- Model Confidence.

The interface also provides input validation and a clear button to reset the entered information.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Tkinter
- Visual Studio Code

## Project Structure

```text
Graduate-Salary-Prediction-ML/
│
├── main.py
├── recent-grads.csv
└── README.md
```

## Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/82430060-debug/Graduate-Salary-Prediction-ML.git
```

**2. Navigate to the project directory**

```bash
cd Graduate-Salary-Prediction-ML
```

**3. Install the required libraries**

```bash
pip install numpy pandas matplotlib scikit-learn
```

**4. Run the project**

```bash
python main.py
```

## Project Purpose

This project demonstrates the practical application of supervised Machine Learning in analyzing graduate employment data and predicting salary categories.

It combines data analysis, preprocessing, feature selection, classification algorithms, model evaluation, and a graphical user interface in one complete project.

---

**Academic Machine Learning Project**
