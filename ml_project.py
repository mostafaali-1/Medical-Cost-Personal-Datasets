import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Lasso, Ridge, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, silhouette_score
import warnings

warnings.filterwarnings('ignore') # لإخفاء التحذيرات غير المهمة

# ==========================================
# 1. Regression Problem (Medical Cost Personal)
# ==========================================
print("--- STARTING PART 1: REGRESSION ---")

# تحميل البيانات مباشرة
url_reg = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df_reg = pd.read_csv(url_reg)

# تجهيز البيانات (Encoding)
le = LabelEncoder()
df_reg['sex'] = le.fit_transform(df_reg['sex'])
df_reg['smoker'] = le.fit_transform(df_reg['smoker'])
df_reg['region'] = le.fit_transform(df_reg['region'])

X_reg = df_reg.drop('charges', axis=1)
y_reg = df_reg['charges']

# تقسيم البيانات
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# Scaling (مهم جداً للـ Regularization)
scaler_reg = StandardScaler()
X_train_reg_scaled = scaler_reg.fit_transform(X_train_reg)
X_test_reg_scaled = scaler_reg.transform(X_test_reg)

# دالة لتدريب الموديلات وتخزين النتائج
results_reg = []

def train_reg_models(X_tr, X_te, prefix="Normal"):
    models = {
        "Linear Regression": LinearRegression(),
        "Lasso (L1)": Lasso(alpha=1.0),
        "Ridge (L2)": Ridge(alpha=1.0)
    }
    
    for name, model in models.items():
        model.fit(X_tr, y_train_reg)
        y_pred = model.predict(X_te)
        r2 = r2_score(y_test_reg, y_pred)
        mse = mean_squared_error(y_test_reg, y_pred)
        results_reg.append({
            "Feature Type": prefix,
            "Model": name,
            "R2 Score": round(r2, 4),
            "MSE": round(mse, 2)
        })

# 1.1 Train Normal Models
train_reg_models(X_train_reg_scaled, X_test_reg_scaled, "Original Features")

# 1.2 Train Polynomial Features (Degree 2)
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train_reg_scaled)
X_test_poly = poly.transform(X_test_reg_scaled)

train_reg_models(X_train_poly, X_test_poly, "Polynomial (Deg=2)")

# عرض جدول المقارنة
df_results_reg = pd.DataFrame(results_reg)
print("\n>>> Regression Comparison Table:")
print(df_results_reg)
print("-" * 50)


# ==========================================
# 2. Classification Problem (Heart Disease)
# ==========================================
print("\n--- STARTING PART 2: CLASSIFICATION ---")

# تحميل البيانات
url_class = "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv"
df_class = pd.read_csv(url_class)

# الداتا نظيفة غالباً، نفصل الـ Target
X_class = df_class.drop('target', axis=1)
y_class = df_class['target']

# تقسيم البيانات
X_train_cl, X_test_cl, y_train_cl, y_test_cl = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

# Scaling (مهم للـ SVM)
scaler_cl = StandardScaler()
X_train_cl = scaler_cl.fit_transform(X_train_cl)
X_test_cl = scaler_cl.transform(X_test_cl)

# تعريف الموديلات
models_class = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM": SVC()
}

results_class = []

for name, model in models_class.items():
    model.fit(X_train_cl, y_train_cl)
    y_pred = model.predict(X_test_cl)
    acc = accuracy_score(y_test_cl, y_pred)
    results_class.append({"Model": name, "Accuracy": round(acc, 4)})

# عرض جدول المقارنة
df_results_class = pd.DataFrame(results_class)
print("\n>>> Classification Comparison Table:")
print(df_results_class)
print("-" * 50)


# ==========================================
# 3. Clustering Problem (Using Heart Data Features)
# ==========================================
print("\n--- STARTING PART 3: CLUSTERING ---")

# سنستخدم نفس بيانات القلب لكن بدون الـ Target
X_cluster = X_class.copy()
# Scaling مهم جداً للـ Clustering
X_cluster_scaled = scaler_cl.fit_transform(X_cluster)

# 3.1 Elbow Method for K-Means
wcss = []
K_range = range(1, 11)

print("Calculating Elbow Method...")
for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X_cluster_scaled)
    wcss.append(kmeans.inertia_)

# رسم الـ Elbow
plt.figure(figsize=(10, 5))
plt.plot(K_range, wcss, marker='o', color='red')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.grid(True)
plt.savefig('elbow_method.png')
# plt.show()

# لنفترض أن الـ Elbow ظهر عند K=2 (لأن الداتا الأصلية فيها مريض/سليم)
# يمكنك تغيير الـ best_k بناء على الرسم، سأختار 2 افتراضياً
best_k = 2 

results_cluster = []

# Model 1: K-Means
kmeans_final = KMeans(n_clusters=best_k, random_state=42)
labels_kmeans = kmeans_final.fit_predict(X_cluster_scaled)
score_kmeans = silhouette_score(X_cluster_scaled, labels_kmeans)
results_cluster.append({"Model": "K-Means", "K": best_k, "Silhouette Score": round(score_kmeans, 4)})

# Model 2: Agglomerative Clustering (Hierarchical)
agg = AgglomerativeClustering(n_clusters=best_k)
labels_agg = agg.fit_predict(X_cluster_scaled)
score_agg = silhouette_score(X_cluster_scaled, labels_agg)
results_cluster.append({"Model": "Agglomerative", "K": best_k, "Silhouette Score": round(score_agg, 4)})

# Model 3: DBSCAN (Density Based)
# DBSCAN لا يحتاج تحديد عدد الـ clusters مسبقاً
dbscan = DBSCAN(eps=2.5, min_samples=5) # قيم تقريبية
labels_db = dbscan.fit_predict(X_cluster_scaled)
# نحسب السكور فقط إذا وجد أكثر من كلاستر واحد وتخلصنا من الضوضاء (-1)
if len(set(labels_db)) > 1:
    score_db = silhouette_score(X_cluster_scaled, labels_db)
    results_cluster.append({"Model": "DBSCAN", "K": len(set(labels_db)) - (1 if -1 in labels_db else 0), "Silhouette Score": round(score_db, 4)})
else:
    results_cluster.append({"Model": "DBSCAN", "K": "Failed to find clusters", "Silhouette Score": "N/A"})

# عرض جدول المقارنة
df_results_cluster = pd.DataFrame(results_cluster)
print("\n>>> Clustering Comparison Table:")
print(df_results_cluster)

print("\n--- PROJECT COMPLETED ---")
