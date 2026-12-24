# Lab L3 - scikit-learn (tested: scikit-learn 1.9)
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import joblib

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print("1) train/test", Xtr.shape, Xte.shape)

# 2. the estimator API: fit -> predict; pipeline keeps scaling inside training data
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
clf.fit(Xtr, ytr)
print(f"2) logistic accuracy {accuracy_score(yte, clf.predict(Xte)):.3f}")
print("   confusion matrix\n", confusion_matrix(yte, clf.predict(Xte)))

# 3. overfitting: on noisy data a deep tree memorizes the training set
from sklearn.datasets import make_classification
Xn, yn = make_classification(n_samples=400, n_features=10, flip_y=0.2, random_state=0)
a, b, c, d = train_test_split(Xn, yn, test_size=0.3, random_state=0)
for depth in (None, 3):
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(a, c)
    print(f"3) tree depth={depth}: train {t.score(a,c):.2f} vs test {t.score(b,d):.2f}")

cv = cross_val_score(clf, X, y, cv=5)                       # 4. cross-validation
print(f"4) 5-fold CV {cv.mean():.3f} ± {cv.std():.3f}")

grid = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [1, 2, 3, 5]}, cv=5)
grid.fit(Xtr, ytr)                                          # 5. hyperparameter search
print("5) best", grid.best_params_, f"cv={grid.best_score_:.3f}")

texts = ["free gift card now", "meeting at 3pm", "win a free prize", "lecture notes attached",
         "claim your free reward", "exam moved to friday"]
labels = [1, 0, 1, 0, 1, 0]                                 # 6. text classification
spam = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(texts, labels)
new = ["free prize inside", "notes for friday"]
print("6) spam?", {t: int(p) for t, p in zip(new, spam.predict(new))})

km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)  # 7. unsupervised
print("7) cluster sizes", np.bincount(km.labels_))

joblib.dump(clf, "lab_l03_model.joblib")                    # 8. save and reload
print("8) reloaded accuracy", round(joblib.load("lab_l03_model.joblib").score(Xte, yte), 3))

# 9. Spot the Bug: scaling BEFORE splitting leaks test info (fix = pipeline, as in step 2)
print("9)", classification_report(yte, clf.predict(Xte), digits=2).splitlines()[-1].strip())
