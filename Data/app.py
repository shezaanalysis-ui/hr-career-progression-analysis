import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Career Progression & Retention Dashboard")
st.write("Palo Alto Networks - HR Analytics")

st.title("Career Progression & Retention Dashboard")
st.write("Palo Alto Networks - HR Analytics")

kpi_summary = pd.read_csv("Data/kpi_summary.csv")

st.header("Career Path Clustering Overview")


st.subheader("Cluster Summary Table")
st.dataframe(kpi_summary)
st.subheader("Attrition Rate by Cluster")
fig, ax = plt.subplots()
ax.bar(kpi_summary['ClusterName'], kpi_summary['AttritionRate'])
ax.set_ylabel("Attrition Rate")
ax.set_xlabel("Cluster")
plt.xticks(rotation=30, ha='right')
st.pyplot(fig)

st.subheader("Average Promotion Gap Ratio by Cluster")
fig2, ax2 = plt.subplots()
ax2.bar(kpi_summary['ClusterName'], kpi_summary['PromotionGapRatio'], color='orange')
ax2.set_ylabel("Promotion Gap Ratio")
ax2.set_xlabel("Cluster")
plt.xticks(rotation=30, ha='right')
st.pyplot(fig2)

st.header("Promotion Gap Monitor")

df = pd.read_csv("Data/hr_dataset.csv")
df['YearsAtCompany_safe'] = df['YearsAtCompany'].replace(0, 1)
df['PromotionGapRatio'] = df['YearsSinceLastPromotion'] / df['YearsAtCompany_safe']
df['RoleStagnationIndex'] = df['YearsInCurrentRole'] / df['YearsAtCompany_safe']

def risk_score(row):
    if row['PromotionGapRatio'] > 0.6 and row['RoleStagnationIndex'] > 0.6:
        return 'High'
    elif row['PromotionGapRatio'] > 0.3:
        return 'Medium'
    else:
        return 'Low'

df['PromotionGapRisk'] = df.apply(risk_score, axis=1)
st.subheader("Promotion Gap Risk Distribution")
risk_counts = df['PromotionGapRisk'].value_counts()
st.bar_chart(risk_counts)
st.subheader("Filter by Department")
selected_dept = st.selectbox("Choose a Department", options=df['Department'].unique())
filtered_df = df[df['Department'] == selected_dept]
st.write(f"Showing {len(filtered_df)} employees in {selected_dept}")
st.dataframe(filtered_df[['Age', 'JobRole', 'PromotionGapRatio', 'RoleStagnationIndex', 'PromotionGapRisk']])

st.header("Retention Opportunity Panel")
retention_opportunities = df[(df['Attrition'] == 0) & (df['PromotionGapRisk'] == 'High')]
st.write(f"**{len(retention_opportunities)} employees** are currently High risk for promotion stagnation but have NOT left yet — these are your priority intervention candidates.")
st.dataframe(retention_opportunities[['Age', 'Department', 'JobRole', 'PromotionGapRatio', 'RoleStagnationIndex']])

st.header("Managerial Insight Dashboard")

df['ManagerStabilityIndicator'] = df['YearsWithCurrManager'] / df['YearsAtCompany_safe']
                                                                  
st.subheader("Manager Stability vs Role Stagnation")
manager_stagnation = df.groupby('PromotionGapRisk')['ManagerStabilityIndicator'].mean()
st.bar_chart(manager_stagnation)

st.subheader("Manager Stability by Attrition Status")
manager_attrition = df.groupby('Attrition')['ManagerStabilityIndicator'].mean()
st.bar_chart(manager_attrition)

st.subheader("Filter by Career Stage")
career_stage = st.selectbox("Choose Career Stage", options=["Early Career (0-3 yrs)", "Mid Career (4-10 yrs)", "Senior (10+ yrs)"])

if career_stage == "Early Career (0-3 yrs)":
    stage_df = df[df['YearsAtCompany'] <= 3]
elif career_stage == "Mid Career (4-10 yrs)":
    stage_df = df[(df['YearsAtCompany'] > 3) & (df['YearsAtCompany'] <= 10)]
else:
    stage_df = df[df['YearsAtCompany'] > 10]

st.write(f"Showing {len(stage_df)} employees in {career_stage}")
st.dataframe(stage_df[['Age', 'Department', 'JobRole', 'YearsAtCompany', 'PromotionGapRisk']])

st.subheader("Quick Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Employees", len(df))
col2.metric("Overall Attrition Rate", f"{df['Attrition'].mean()*100:.1f}%")
col3.metric("High Risk Employees", len(df[df['PromotionGapRisk'] == 'High']))