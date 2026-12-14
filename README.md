# **HDA – All 8 Practical Experiments**

**Complete simplified codes** from your PDF, in the same experiment sequence: 1, 2, 3, 5, 6, 8, 10 and 12.

## **Experiment 1 – Clean, Integrate and Transform EHR**

```
import pandas as pdimport numpy as npfrom sklearn.preprocessing import LabelEncoder, StandardScalerdf = pd.read_csv("EHR.csv")df = df.drop_duplicates().copy()num_cols = df.select_dtypes(include=np.number).columnscat_cols = df.select_dtypes(include="object").columnsfor col in num_cols:    df[col] = df[col].fillna(df[col].median())    q1 = df[col].quantile(0.25)    q3 = df[col].quantile(0.75)    iqr = q3 - q1    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)for col in cat_cols:    df[col] = df[col].fillna(df[col].mode()[0])    df[col] = LabelEncoder().fit_transform(df[col].astype(str))df[num_cols] = StandardScaler().fit_transform(df[num_cols])df["patient_id"] = df.indextable1 = df[["patient_id", cat_cols[0]]]table2 = df[["patient_id", num_cols[0]]]result = pd.merge(table1, table2, on="patient_id")print("Final Shape:", result.shape)print(result.head())
```

## **Experiment 2 – Data Analysis and Visualization on EHR**

```
import pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsdf = pd.read_csv("patients.csv")df = df.drop_duplicates().dropna()print(df.describe())num_cols = df.select_dtypes(include="number").columnscat_cols = df.select_dtypes(include="object").columnsplt.figure(figsize=(6, 4))sns.histplot(df[num_cols[0]], bins=20, kde=True)plt.title("Numerical Data Distribution")plt.show()plt.figure(figsize=(6, 4))sns.countplot(data=df, x=cat_cols[0])plt.title("Category Frequency")plt.show()plt.figure(figsize=(6, 4))sns.boxplot(data=df, x=cat_cols[0], y=num_cols[0])plt.title("Group Comparison")plt.show()plt.figure(figsize=(7, 5))sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f")plt.title("Correlation Heatmap")plt.show()
```

## **Experiment 3 – Biomedical Image Preprocessing**

```
import osimport cv2import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snspath = "eye_dataset"classes = os.listdir(path)data = []for cls in classes:    folder = os.path.join(path, cls)    for file in os.listdir(folder)[:50]:        img = cv2.imread(os.path.join(folder, file), 0)        if img is None:            continue        img = cv2.resize(img, (224, 224))        blur = cv2.GaussianBlur(img, (5, 5), 0)        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))        enhanced = clahe.apply(blur)        normalized = enhanced / 255.0        data.append({            "Class": cls,            "Mean": np.mean(enhanced),            "Std": np.std(enhanced),            "Max": np.max(enhanced)        })
```

## **Experiment 5 – Named Entity Recognition (NER)**

```
import pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsimport spacyfrom collections import Counterdf = pd.read_csv("Clinical_datset.csv").dropna(subset=["transcription"])try:    nlp = spacy.load("en_ner_bc5cdr_md")except:    nlp = spacy.load("en_core_web_sm")entities = []for text in df["transcription"].head(50):    doc = nlp(str(text))    for ent in doc.ents:        entities.append((ent.text.lower().strip(), ent.label_))counts = Counter(entities).most_common(10)result = pd.DataFrame(    [(name, label, count) for (name, label), count in counts],    columns=["Entity", "Type", "Count"])print(result)plt.figure(figsize=(8, 4))sns.barplot(data=result, x="Count", y="Entity", hue="Type")plt.title("Top Clinical Entities")plt.show()
```

## **Experiment 6 – Sentiment Analysis of Clinical Notes**

```
import pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom vaderSentiment.vaderSentiment import SentimentIntensityAnalyzerfrom sklearn.feature_extraction.text import TfidfVectorizerfrom sklearn.model_selection import train_test_splitfrom sklearn.linear_model import LogisticRegressionfrom sklearn.metrics import accuracy_score, classification_report, confusion_matrixdf = pd.read_csv("Clinical_datset.csv").dropna(subset=["transcription"]).copy()df["clean_text"] = df["transcription"].str.lower().str.replace(    r"[^a-z\s]", "", regex=True)analyzer = SentimentIntensityAnalyzer()def get_sentiment(text):    score = analyzer.polarity_scores(text)["compound"]    if score >= 0.05:        return "Positive"    elif score <= -0.05:        return "Negative"    else:        return "Neutral"df["sentiment"] = df["clean_text"].apply(get_sentiment)tfidf = TfidfVectorizer(max_features=3000, stop_words="english")X = tfidf.fit_transform(df["clean_text"])y = df["sentiment"]X_train, X_test, y_train, y_test = train_test_split(    X, y, test_size=0.2, random_state=42)model = LogisticRegression(max_iter=1000)model.fit(X_train, y_train)y_pred = model.predict(X_test)print("Accuracy:", accuracy_score(y_test, y_pred))print(classification_report(y_test, y_pred))sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d")plt.title("Sentiment Confusion Matrix")plt.show()
```

## **Experiment 8 – Diagnose Disease Risk from Patient Data**

```
import pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_splitfrom sklearn.preprocessing import StandardScaler, LabelEncoderfrom sklearn.ensemble import RandomForestClassifierfrom sklearn.metrics import (    accuracy_score, precision_score, recall_score,    f1_score, roc_auc_score, roc_curve, confusion_matrix)df = pd.read_csv("cardio_train.csv", sep=";")df = df.drop(columns=["id"], errors="ignore")df = df.drop_duplicates().dropna()for col in df.select_dtypes(include="object").columns:    df[col] = LabelEncoder().fit_transform(df[col].astype(str))X = df.drop(columns=["cardio"])y = df["cardio"]X_train, X_test, y_train, y_test = train_test_split(    X, y, test_size=0.2, random_state=42, stratify=y)scaler = StandardScaler()X_train = scaler.fit_transform(X_train)X_test = scaler.transform(X_test)model = RandomForestClassifier(n_estimators=100, random_state=42)model.fit(X_train, y_train)y_pred = model.predict(X_test)y_prob = model.predict_proba(X_test)[:, 1]print("Accuracy:", accuracy_score(y_test, y_pred))print("Precision:", precision_score(y_test, y_pred))print("Recall:", recall_score(y_test, y_pred))print("F1 Score:", f1_score(y_test, y_pred))print("ROC-AUC:", roc_auc_score(y_test, y_prob))sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d")plt.title("Confusion Matrix")plt.show()fpr, tpr, _ = roc_curve(y_test, y_prob)plt.plot(fpr, tpr, label="ROC Curve")plt.plot([0, 1], [0, 1], "k--")plt.title("ROC Curve")plt.legend()plt.show()pd.Series(model.feature_importances_, index=X.columns).sort_values().plot(kind="barh")plt.title("Feature Importance")plt.show()
```

## **Experiment 10 – Social Media Analytics for Outbreak Prediction**

```
import pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_splitfrom sklearn.feature_extraction.text import TfidfVectorizerfrom sklearn.ensemble import RandomForestClassifierfrom sklearn.metrics import (    accuracy_score, precision_score, recall_score,    f1_score, confusion_matrix)df = pd.read_csv("outbreak_data.csv")df = df.drop_duplicates().dropna()if "date" in df.columns:    df["date"] = pd.to_datetime(df["date"], errors="coerce")    df.groupby(df["date"].dt.to_period("D"))["outbreak"].mean().plot(        figsize=(10, 4)    )    plt.title("Daily Outbreak Trend")    plt.ylabel("Outbreak Rate")    plt.show()if "text" in df.columns:    vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")    X = vectorizer.fit_transform(df["text"].astype(str))else:    X = df.drop(columns=["outbreak", "date"], errors="ignore")y = df["outbreak"]X_train, X_test, y_train, y_test = train_test_split(    X, y, test_size=0.2, random_state=42, stratify=y
```

## **Experiment 12 – Visual Analytics for Healthcare Data**

```
import pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsdf = pd.read_csv("healthcare_dataset.csv")df = df.drop_duplicates().dropna().copy()if "Date of Admission" in df.columns and "Discharge Date" in df.columns:    df["Date of Admission"] = pd.to_datetime(df["Date of Admission"])    df["Discharge Date"] = pd.to_datetime(df["Discharge Date"])    df["Length of Stay"] = (        df["Discharge Date"] - df["Date of Admission"]    ).dt.daysplt.figure(figsize=(7, 4))sns.histplot(df["Age"], bins=20, kde=True)plt.title("Patient Age Distribution")plt.show()plt.figure(figsize=(9, 4))sns.boxplot(data=df, x="Medical Condition", y="Billing Amount")plt.xticks(rotation=30)plt.title("Billing Amount by Medical Condition")plt.show()plt.figure(figsize=(7, 4))sns.scatterplot(    data=df.head(1000),    x="Age",    y="Billing Amount",    hue="Test Results",    alpha=0.6)plt.title("Age vs Billing Amount")plt.show()plt.figure(figsize=(7, 5))sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f")plt.title("Correlation Heatmap")plt.show()if "Date of Admission" in df.columns:    df.set_index("Date of Admission").resample("ME").size().plot(        figsize=(10, 4)    )    plt.title("Monthly Hospital Admissions")    plt.ylabel("Number of Patients")    plt.show()
```
