import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
df= pd.read_csv(r"C:\Users\DELL\OneDrive\Desktop\Palo_Alto_project\Data\hr_dataset.csv")
print(df.shape)
print(df.head())           
print(df.columns)
print(df.isnull().sum()) 
print(df.info())
print(df.duplicated().sum())

print(df.describe())
print(df['Department'].unique())
print(df['JobRole'].unique())
print(df['BusinessTravel'].unique())
print(df['OverTime'].unique())
print(df['Gender'].unique())
print(df['MaritalStatus'].unique())
print(df['EducationField'].unique())
print(df['Attrition'].value_counts())
print((df['YearsSinceLastPromotion'] > df['YearsAtCompany']).sum())

print(df.groupby('Department')['Attrition'].mean())
print(df.groupby('JobRole')['Attrition'].mean())
print(df.groupby('OverTime')['Attrition'].mean())
print(df.groupby('Attrition')['YearsSinceLastPromotion'].mean())
print(df.groupby('Attrition')['JobSatisfaction'].mean())

#Feature Engineering
df['YearsAtCompany_safe'] = df['YearsAtCompany'].replace(0, 1)
df['PromotionGapRatio'] = df['YearsSinceLastPromotion'] / df['YearsAtCompany_safe']
df['RoleStagnationIndex'] = df['YearsInCurrentRole'] / df['YearsAtCompany_safe']
df['TrainingIntensityScore'] = df['TrainingTimesLastYear'] / df['YearsAtCompany_safe']
df['ManagerStabilityIndicator'] = df['YearsWithCurrManager'] / df['YearsAtCompany_safe']
print(df[['PromotionGapRatio', 'RoleStagnationIndex', 'TrainingIntensityScore', 'ManagerStabilityIndicator']].head())

#Encoding Categorical Columns
categorical_cols = ['Department', 'JobRole', 'BusinessTravel', 'OverTime', 
                    'Gender', 'MaritalStatus', 'EducationField']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
print(df_encoded.shape)
print(df_encoded.columns)

scaler = StandardScaler()
df_scaled = df_encoded.copy()
scaled_values = scaler.fit_transform(df_scaled)
df_scaled = pd.DataFrame(scaled_values, columns=df_encoded.columns)

print(df_scaled.shape)
print(df_scaled.head())

wcss = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(2, 11), wcss, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.savefig('elbow_plot.png')
plt.show()
print(wcss)

optimal_k = 4 
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans_final.fit_predict(df_scaled)

print(df['Cluster'].value_counts())
print(df.groupby('Cluster')[['PromotionGapRatio', 'RoleStagnationIndex', 'TrainingIntensityScore', 'Attrition']].mean())

hierarchical = AgglomerativeClustering(n_clusters=optimal_k)
df['Cluster_Hierarchical'] = hierarchical.fit_predict(df_scaled)
print(pd.crosstab(df['Cluster'], df['Cluster_Hierarchical']))
cluster_summary = df.groupby('Cluster')[['Age','YearsAtCompany','PromotionGapRatio','RoleStagnationIndex','TrainingIntensityScore','ManagerStabilityIndicator','Attrition']].mean()
print(cluster_summary)

cluster_names = {
    0: 'Veteran Stable Contributor',
    1: 'Mid-Career Promotion-Stalled',
    2: 'New Hire High Flight Risk',
    3: 'Mid-Career Stagnant but Loyal'
}

df['ClusterName'] = df['Cluster'].map(cluster_names)
print(df['ClusterName'].value_counts())

def risk_score(row):
    if row['PromotionGapRatio'] > 0.6 and row['RoleStagnationIndex'] > 0.6:
        return 'High'
    elif row['PromotionGapRatio'] > 0.3:
        return 'Medium'
    else:
        return 'Low'

df['PromotionGapRisk'] = df.apply(risk_score, axis=1)
print(df['PromotionGapRisk'].value_counts())
print(df.groupby('PromotionGapRisk')['Attrition'].mean())

retention_opportunities = df[(df['Attrition'] == 0) & (df['PromotionGapRisk'] == 'High')]
print(retention_opportunities.shape)
print(retention_opportunities[['Age', 'Department', 'JobRole', 'PromotionGapRatio', 'RoleStagnationIndex']].head(10))

print(df.groupby('Cluster')['ManagerStabilityIndicator'].mean())
print(df.groupby('PromotionGapRisk')['ManagerStabilityIndicator'].mean())
print(df.groupby('Attrition')['ManagerStabilityIndicator'].mean())

kpi_summary = df.groupby('ClusterName').agg({
    'Age': 'mean',
    'YearsAtCompany': 'mean',
    'PromotionGapRatio': 'mean',
    'RoleStagnationIndex': 'mean',
    'TrainingIntensityScore': 'mean',
    'ManagerStabilityIndicator': 'mean',
    'Attrition': 'mean',
    'PromotionGapRisk': lambda x: x.value_counts().idxmax()  # most common risk level in this cluster
}).rename(columns={'Attrition': 'AttritionRate', 'PromotionGapRisk': 'MostCommonRiskLevel'})
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print(kpi_summary)
kpi_summary.to_csv('Data/kpi_summary.csv')
print("Saved kpi_summary.csv successfully")