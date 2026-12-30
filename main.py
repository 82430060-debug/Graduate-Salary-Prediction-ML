
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)



df = pd.read_csv("recent-grads.csv")

print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


print("\nMedian Salary Statistics:")
print(df["Median"].describe())

plt.figure(figsize=(8, 5))
plt.hist(df["Median"], bins=15, edgecolor="black")
plt.xlabel("Median Salary")
plt.ylabel("Number of Majors")
plt.title("Distribution of Median Salaries")
plt.tight_layout()
plt.show()

correlation_matrix = df.corr(numeric_only=True)

print("\nCorrelation Matrix:")
print(correlation_matrix)

print(
    "\nCorrelation between Total Graduates and Median Salary:",
    correlation_matrix.loc["Total", "Median"]
)

plt.figure(figsize=(8, 5))
plt.scatter(df["Total"], df["Median"])
plt.xlabel("Total Graduates")
plt.ylabel("Median Salary")
plt.title("Total Graduates vs Median Salary")
plt.tight_layout()
plt.show()



def categorize_salary(salary):

    if salary <= 33000:
        return "Low"

    elif salary <= 45000:
        return "Medium"

    else:
        return "High"


df["Salary_Category"] = df["Median"].apply(categorize_salary)

print("\nSalary Category Distribution:")
print(df["Salary_Category"].value_counts())

print("\nSample of Target Variable:")
print(df[["Major", "Median", "Salary_Category"]].head(10))




features_with_major = [
    "Major",
    "Major_category",
    "Total",
    "Sample_size",
    "Employed",
    "Full_time",
    "Part_time",
    "Unemployed",
    "Unemployment_rate",
    "College_jobs",
    "Non_college_jobs"
]

features_without_major = [
    "Major_category",
    "Total",
    "Sample_size",
    "Employed",
    "Full_time",
    "Part_time",
    "Unemployed",
    "Unemployment_rate",
    "College_jobs",
    "Non_college_jobs"
]

y = df["Salary_Category"]

numeric_columns = [
    "Total",
    "Sample_size",
    "Employed",
    "Full_time",
    "Part_time",
    "Unemployed",
    "Unemployment_rate",
    "College_jobs",
    "Non_college_jobs"
]



def run_experiment(selected_features, experiment_name):

    print("\n")
    print("=" * 65)
    print(experiment_name)
    print("=" * 65)

    X = df[selected_features].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0
    )

    
    X_train = pd.get_dummies(X_train, dtype=int)
    X_test = pd.get_dummies(X_test, dtype=int)

   
    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    print("\nAre training and testing columns identical?")
    print(X_train.columns.equals(X_test.columns))

   
    mean_values = X_train[numeric_columns].mean()

    X_train[numeric_columns] = X_train[numeric_columns].fillna(
        mean_values
    )

    X_test[numeric_columns] = X_test[numeric_columns].fillna(
        mean_values
    )

    print("\nMissing values in training data:")
    print(X_train.isnull().sum().sum())

    print("Missing values in testing data:")
    print(X_test.isnull().sum().sum())

    # Scale numerical features
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    scaler = StandardScaler()

    X_train_scaled[numeric_columns] = scaler.fit_transform(
        X_train[numeric_columns]
    )

    X_test_scaled[numeric_columns] = scaler.transform(
        X_test[numeric_columns]
    )

  
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),

        "KNN": KNeighborsClassifier(),

        "Decision Tree": DecisionTreeClassifier(
            random_state=0
        ),

        "Random Forest": RandomForestClassifier(
            random_state=0
        ),

        "Naive Bayes": GaussianNB()
    }

    predictions = {}
    trained_models = {}

    
    for model_name, model in models.items():

        if model_name in [
            "Logistic Regression",
            "KNN",
            "Naive Bayes"
        ]:

            model.fit(X_train_scaled, y_train)
            prediction = model.predict(X_test_scaled)

        else:

            model.fit(X_train, y_train)
            prediction = model.predict(X_test)

        predictions[model_name] = prediction
        trained_models[model_name] = model


    comparison = []

    for model_name, prediction in predictions.items():

        accuracy = accuracy_score(y_test, prediction)

        precision = precision_score(
            y_test,
            prediction,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            prediction,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            prediction,
            average="weighted",
            zero_division=0
        )

        comparison.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1
        })

        print("\n====================================")
        print(model_name)
        print("====================================")

        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1-score:", f1)

        print("\nConfusion Matrix:")

        print(confusion_matrix(
            y_test,
            prediction,
            labels=["High", "Low", "Medium"]
        ))

        print("\nClassification Report:")

        print(classification_report(
            y_test,
            prediction,
            zero_division=0
        ))

    comparison_df = pd.DataFrame(comparison)

    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))

    return {
        "comparison": comparison_df,
        "predictions": predictions,
        "models": trained_models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "mean_values": mean_values
    }



experiment_with_major = run_experiment(
    features_with_major,
    "EXPERIMENT 1: INCLUDING MAJOR"
)


experiment_without_major = run_experiment(
    features_without_major,
    "EXPERIMENT 2: WITHOUT MAJOR"
)



print("\n")
print("=" * 65)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 65)

final_comparison = pd.DataFrame({
    "Model": experiment_without_major["comparison"]["Model"],

    "Accuracy With Major":
        experiment_with_major["comparison"]["Accuracy"],

    "Accuracy Without Major":
        experiment_without_major["comparison"]["Accuracy"],

    "F1 With Major":
        experiment_with_major["comparison"]["F1-score"],

    "F1 Without Major":
        experiment_without_major["comparison"]["F1-score"]
})

print(final_comparison.to_string(index=False))



models_names = final_comparison["Model"]

x = np.arange(len(models_names))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    final_comparison["Accuracy With Major"],
    width,
    label="With Major"
)

plt.bar(
    x + width / 2,
    final_comparison["Accuracy Without Major"],
    width,
    label="Without Major"
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.xticks(x, models_names, rotation=20)
plt.legend()
plt.tight_layout()
plt.show()



final_model = experiment_without_major["models"]["Random Forest"]

final_columns = experiment_without_major["X_train"].columns

final_mean_values = experiment_without_major["mean_values"]

print("\nFinal Model: Random Forest")
print("Selected Experiment: Without Major")

print(
    "Final Model Accuracy:",
    accuracy_score(
        experiment_without_major["y_test"],
        experiment_without_major["predictions"]["Random Forest"]
    )
)



root = tk.Tk()

root.title("Salary Category Prediction")

root.geometry("1050x850")
root.minsize(850, 650)

root.configure(bg="#F5F7FA")


# Colors
BG_COLOR = "#F5F7FA"
CARD_COLOR = "#FFFFFF"
TEXT_COLOR = "#202124"
SECONDARY_COLOR = "#6B7280"
ACCENT_COLOR = "#10A37F"
BORDER_COLOR = "#E5E7EB"


root.grid_rowconfigure(1, weight=1)
root.grid_columnconfigure(0, weight=1)


header = tk.Frame(
    root,
    bg=BG_COLOR
)

header.grid(
    row=0,
    column=0,
    sticky="ew",
    padx=35,
    pady=(22, 12)
)

title_label = tk.Label(
    header,
    text="Salary Category Prediction",
    font=("Segoe UI", 23, "bold"),
    bg=BG_COLOR,
    fg=TEXT_COLOR
)

title_label.pack(anchor="w")

subtitle_label = tk.Label(
    header,
    text="Enter graduate statistics to predict the salary category.",
    font=("Segoe UI", 10),
    bg=BG_COLOR,
    fg=SECONDARY_COLOR
)

subtitle_label.pack(anchor="w", pady=(5, 0))


content_area = tk.Frame(
    root,
    bg=BG_COLOR
)

content_area.grid(
    row=1,
    column=0,
    sticky="nsew",
    padx=35
)

content_area.grid_rowconfigure(0, weight=1)
content_area.grid_columnconfigure(0, weight=1)


canvas = tk.Canvas(
    content_area,
    bg=BG_COLOR,
    highlightthickness=0
)

scrollbar = ttk.Scrollbar(
    content_area,
    orient="vertical",
    command=canvas.yview
)

canvas.configure(
    yscrollcommand=scrollbar.set
)

canvas.grid(
    row=0,
    column=0,
    sticky="nsew"
)

scrollbar.grid(
    row=0,
    column=1,
    sticky="ns"
)


form_frame = tk.Frame(
    canvas,
    bg=CARD_COLOR,
    padx=30,
    pady=25
)

form_window = canvas.create_window(
    (0, 0),
    window=form_frame,
    anchor="nw"
)


def update_scroll_region(event=None):

    canvas.configure(
        scrollregion=canvas.bbox("all")
    )


def resize_form(event):

    canvas.itemconfigure(
        form_window,
        width=event.width
    )


form_frame.bind(
    "<Configure>",
    update_scroll_region
)

canvas.bind(
    "<Configure>",
    resize_form
)


def on_mousewheel(event):

    canvas.yview_scroll(
        int(-1 * (event.delta / 120)),
        "units"
    )


canvas.bind_all(
    "<MouseWheel>",
    on_mousewheel
)



form_title = tk.Label(
    form_frame,
    text="Graduate Information",
    font=("Segoe UI", 16, "bold"),
    bg=CARD_COLOR,
    fg=TEXT_COLOR
)

form_title.grid(
    row=0,
    column=0,
    columnspan=2,
    sticky="w",
    pady=(0, 5)
)

form_description = tk.Label(
    form_frame,
    text="Provide the following information about the major.",
    font=("Segoe UI", 10),
    bg=CARD_COLOR,
    fg=SECONDARY_COLOR
)

form_description.grid(
    row=1,
    column=0,
    columnspan=2,
    sticky="w",
    pady=(0, 20)
)



form_frame.grid_columnconfigure(0, weight=1)
form_frame.grid_columnconfigure(1, weight=1)

input_variables = {}


def create_input(label_text, row, column, default_value=""):

    field_frame = tk.Frame(
        form_frame,
        bg=CARD_COLOR
    )

    field_frame.grid(
        row=row,
        column=column,
        sticky="ew",
        padx=10,
        pady=9
    )

    label = tk.Label(
        field_frame,
        text=label_text,
        font=("Segoe UI", 10, "bold"),
        bg=CARD_COLOR,
        fg=TEXT_COLOR
    )

    label.pack(anchor="w", pady=(0, 6))

    variable = tk.StringVar(
        value=str(default_value)
    )

    entry = tk.Entry(
        field_frame,
        textvariable=variable,
        font=("Segoe UI", 11),
        bg="#F9FAFB",
        fg=TEXT_COLOR,
        relief="solid",
        bd=1,
        highlightthickness=0
    )

    entry.pack(
        fill="x",
        ipady=9
    )

    input_variables[label_text] = variable


category_frame = tk.Frame(
    form_frame,
    bg=CARD_COLOR
)

category_frame.grid(
    row=2,
    column=0,
    columnspan=2,
    sticky="ew",
    padx=10,
    pady=9
)

category_label = tk.Label(
    category_frame,
    text="Major Category",
    font=("Segoe UI", 10, "bold"),
    bg=CARD_COLOR,
    fg=TEXT_COLOR
)

category_label.pack(anchor="w", pady=(0, 6))

category_variable = tk.StringVar()

categories = sorted(
    df["Major_category"].dropna().unique().tolist()
)

category_dropdown = ttk.Combobox(
    category_frame,
    textvariable=category_variable,
    values=categories,
    state="readonly",
    font=("Segoe UI", 11)
)

category_dropdown.pack(
    fill="x",
    ipady=5
)

if categories:
    category_dropdown.current(0)


# Two-column fields
create_input("Total Graduates", 3, 0)
create_input("Sample Size", 3, 1)

create_input("Employed", 4, 0)
create_input("Full Time", 4, 1)

create_input("Part Time", 5, 0)
create_input("Unemployed", 5, 1)

create_input("Unemployment Rate", 6, 0)
create_input("College Jobs", 6, 1)

create_input("Non-College Jobs", 7, 0)


result_frame = tk.Frame(
    form_frame,
    bg="#F0FDF9",
    highlightbackground="#B7E4D7",
    highlightthickness=1,
    padx=20,
    pady=18
)

result_title = tk.Label(
    result_frame,
    text="Prediction Result",
    font=("Segoe UI", 12, "bold"),
    bg="#F0FDF9",
    fg=TEXT_COLOR
)

result_title.pack(anchor="w")

result_label = tk.Label(
    result_frame,
    text="Your predicted salary category will appear here.",
    font=("Segoe UI", 13, "bold"),
    bg="#F0FDF9",
    fg=ACCENT_COLOR,
    wraplength=700
)

result_label.pack(anchor="w", pady=(10, 0))

def predict_salary():

    try:

        if not category_variable.get():

            messagebox.showerror(
                "Missing Information",
                "Please select a Major Category."
            )

            return

        total = float(input_variables["Total Graduates"].get())
        sample_size = float(input_variables["Sample Size"].get())
        employed = float(input_variables["Employed"].get())
        full_time = float(input_variables["Full Time"].get())
        part_time = float(input_variables["Part Time"].get())
        unemployed = float(input_variables["Unemployed"].get())
        unemployment_rate = float(
            input_variables["Unemployment Rate"].get()
        )
        college_jobs = float(input_variables["College Jobs"].get())
        non_college_jobs = float(
            input_variables["Non-College Jobs"].get()
        )

        values = [
            total,
            sample_size,
            employed,
            full_time,
            part_time,
            unemployed,
            unemployment_rate,
            college_jobs,
            non_college_jobs
        ]

        if any(value < 0 for value in values):

            messagebox.showerror(
                "Invalid Input",
                "Please enter non-negative numbers."
            )

            return

        new_data = pd.DataFrame([{
            "Major_category": category_variable.get(),
            "Total": total,
            "Sample_size": sample_size,
            "Employed": employed,
            "Full_time": full_time,
            "Part_time": part_time,
            "Unemployed": unemployed,
            "Unemployment_rate": unemployment_rate,
            "College_jobs": college_jobs,
            "Non_college_jobs": non_college_jobs
        }])

        # Encode categorical feature
        new_data = pd.get_dummies(
            new_data,
            dtype=int
        )

        # Match training columns
        new_data = new_data.reindex(
            columns=final_columns,
            fill_value=0
        )

       
        new_data[numeric_columns] = new_data[numeric_columns].fillna(
            final_mean_values
        )

        
        prediction = final_model.predict(new_data)

        predicted_category = prediction[0]

     
        probabilities = final_model.predict_proba(new_data)[0]

        confidence = max(probabilities) * 100

        result_frame.grid(
            row=8,
            column=0,
            columnspan=2
            sticky="ew",
            padx=10,
            pady=(25, 5)
        )

        result_label.config(
            text=(
                f"Predicted Salary Category: {predicted_category}\n"
                f"Model Confidence: {confidence:.2f}%"
            )
        )

        canvas.update_idletasks()

        canvas.configure(
            scrollregion=canvas.bbox("all")
        )

        canvas.yview_moveto(1.0)

    except ValueError:

        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numerical values in all fields."
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


def clear_form():

    for variable in input_variables.values():

        variable.set("")

    if categories:
        category_dropdown.current(0)

    result_frame.grid_remove()

    canvas.yview_moveto(0)


button_area = tk.Frame(
    root,
    bg=BG_COLOR,
    padx=35,
    pady=15
)

button_area.grid(
    row=2,
    column=0,
    sticky="ew"
)

button_area.grid_columnconfigure(0, weight=1)


clear_button = tk.Button(
    button_area,
    text="CLEAR",
    command=clear_form,
    font=("Segoe UI", 10, "bold"),
    bg="#E5E7EB",
    fg=TEXT_COLOR,
    activebackground="#D1D5DB",
    relief="flat",
    cursor="hand2",
    padx=25,
    pady=13
)

clear_button.pack(
    side="left",
    padx=(0, 12)
)


submit_button = tk.Button(
    button_area,
    text="SUBMIT / PREDICT",
    command=predict_salary,
    font=("Segoe UI", 11, "bold"),
    bg=ACCENT_COLOR,
    fg="white",
    activebackground="#0D8F70",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=35,
    pady=13
)

submit_button.pack(
    side="right"
)

footer = tk.Label(
    root,
    text="Machine Learning Project | Salary Category Classification",
    font=("Segoe UI", 9),
    bg=BG_COLOR,
    fg=SECONDARY_COLOR
)

footer.grid(
    row=3,
    column=0,
    pady=(0, 10)
)

root.mainloop()
