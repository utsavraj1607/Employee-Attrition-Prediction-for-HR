import json
import os

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, HRFlowable
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = os.path.join(BASE, "outputs", "metrics")
FIGURES = os.path.join(BASE, "outputs", "figures")
PREDICTIONS = os.path.join(BASE, "outputs", "predictions")
MODELS = os.path.join(BASE, "models")
OUT_PATH = os.path.join(BASE, "reports", "executive_hr_report.pdf")

FEATURE_LABELS = {
    "num__MonthlyIncome": "Monthly Income",
    "num__Age": "Employee Age",
    "num__TotalWorkingYears": "Total Working Years (Experience)",
    "num__YearsAtCompany": "Years at Company",
    "cat__OverTime_Yes": "Working Overtime",
    "num__YearsWithCurrManager": "Years With Current Manager",
    "num__DailyRate": "Daily Rate",
    "num__DistanceFromHome": "Distance From Home",
    "num__MonthlyRate": "Monthly Rate",
    "num__StockOptionLevel": "Stock Option Level",
    "num__NumCompaniesWorked": "Number of Companies Worked",
    "num__HourlyRate": "Hourly Rate",
    "num__YearsInCurrentRole": "Years in Current Role",
    "num__PercentSalaryHike": "Percent Salary Hike",
    "num__JobLevel": "Job Level",
}


def label(feat):
    return FEATURE_LABELS.get(feat, feat.replace("num__", "").replace("cat__", "").replace("_", " "))


def load_data():
    df = pd.read_csv(os.path.join(BASE, "data", "employee_data.csv"))
    comparison = pd.read_csv(os.path.join(METRICS, "model_comparison.csv"))
    dept_risk = pd.read_csv(os.path.join(METRICS, "department_risk.csv"))
    rf_importance = pd.read_csv(os.path.join(METRICS, "rf_feature_importance.csv"))
    watchlist = pd.read_csv(os.path.join(PREDICTIONS, "at_risk_watchlist.csv"))
    with open(os.path.join(MODELS, "model_metadata.json")) as f:
        metadata = json.load(f)
    return df, comparison, dept_risk, rf_importance, watchlist, metadata


def build():
    df, comparison, dept_risk, rf_importance, watchlist, metadata = load_data()

    total_employees = len(df)
    attrition_count = (df["Attrition"] == "Yes").sum()
    attrition_rate = attrition_count / total_employees * 100

    top3 = metadata["top3_drivers"]
    top3_labels = [label(f) for f in top3]
    final_model_name = metadata["final_model_name"]
    final_metrics = metadata["final_model_metrics"]

    high_risk_count = (watchlist["Risk_Category"] == "High").sum()
    medium_risk_count = (watchlist["Risk_Category"] == "Medium").sum()

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleBig", fontSize=24, leading=28, textColor=colors.HexColor("#1a2540"), spaceAfter=6, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="Subtitle", fontSize=12, leading=16, textColor=colors.HexColor("#5a6b8c"), spaceAfter=16))
    styles.add(ParagraphStyle(name="H1", fontSize=15, leading=18, textColor=colors.HexColor("#1a2540"), spaceBefore=16, spaceAfter=8, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="H2", fontSize=12, leading=15, textColor=colors.HexColor("#2c3e63"), spaceBefore=10, spaceAfter=6, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="Body", fontSize=10, leading=15, textColor=colors.HexColor("#22293b"), spaceAfter=8))
    styles.add(ParagraphStyle(name="BodySmall", fontSize=9, leading=13, textColor=colors.HexColor("#4a5468"), spaceAfter=6))
    styles.add(ParagraphStyle(name="BulletItem", fontSize=10, leading=14, textColor=colors.HexColor("#22293b"), leftIndent=14, spaceAfter=4, bulletIndent=4))
    styles.add(ParagraphStyle(name="StatNum", fontSize=22, leading=24, textColor=colors.HexColor("#c0392b"), fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="StatLabel", fontSize=9, leading=12, textColor=colors.HexColor("#5a6b8c")))

    story = []

    # ---------------- Title Page / Header --------------------------
    story.append(Paragraph("Employee Attrition Analytics", styles["TitleBig"]))
    story.append(Paragraph("Executive Report for HR Leadership", styles["Subtitle"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#c9d0e0"), spaceAfter=14))

    # ---------------- Executive Summary -----------------------------
    story.append(Paragraph("Executive Summary", styles["H1"]))
    story.append(Paragraph(
        f"This report analyzes workforce data for {total_employees:,} employees to identify who is "
        f"likely to leave the organization, why, and what HR can do about it. A machine learning "
        f"model was trained and evaluated on held-out data to predict attrition risk at the "
        f"individual employee level, and its results were combined with exploratory analysis to "
        f"surface the strongest drivers of turnover.",
        styles["Body"]
    ))
    story.append(Paragraph(
        f"The current attrition rate stands at {attrition_rate:.1f}% ({attrition_count} of "
        f"{total_employees:,} employees). The three factors most strongly associated with "
        f"predicted attrition risk are <b>{top3_labels[0]}</b>, <b>{top3_labels[1]}</b>, and "
        f"<b>{top3_labels[2]}</b>. {medium_risk_count + high_risk_count} employees currently fall "
        f"into the Medium or High risk categories and are recommended for proactive retention "
        f"review, with {high_risk_count} of those flagged as High risk.",
        styles["Body"]
    ))

    # Stat row
    stat_table = Table([
        [Paragraph(f"{attrition_rate:.1f}%", styles["StatNum"]),
         Paragraph(f"{high_risk_count}", styles["StatNum"]),
         Paragraph(f"{final_metrics['Recall']*100:.0f}%", styles["StatNum"])],
        [Paragraph("Overall Attrition Rate", styles["StatLabel"]),
         Paragraph("High-Risk Employees Identified", styles["StatLabel"]),
         Paragraph("Model Recall on At-Risk Employees", styles["StatLabel"])],
    ], colWidths=[2.1*inch, 2.1*inch, 2.1*inch])
    stat_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#e0e4ee")),
    ]))
    story.append(Spacer(1, 6))
    story.append(stat_table)
    story.append(Spacer(1, 10))

    # ---------------- Dataset Overview -----------------------------
    story.append(Paragraph("Dataset Overview", styles["H1"]))
    story.append(Paragraph(
        f"The analysis is based on a workforce dataset of {total_employees:,} employee records, "
        f"covering demographics (age, distance from home), job details (department, role, job "
        f"level), compensation (monthly income, salary hikes, stock options), engagement "
        f"(job satisfaction, work-life balance, environment satisfaction), and tenure "
        f"(years at company, years since last promotion, years with current manager). The data "
        f"contained no missing values or duplicate records requiring cleanup.",
        styles["Body"]
    ))

    # ---------------- Attrition Overview -----------------------------
    story.append(Paragraph("Attrition Overview", styles["H1"]))
    story.append(Paragraph(
        f"{attrition_count} of {total_employees:,} employees ({attrition_rate:.1f}%) have left the "
        f"organization according to the historical data analyzed. This is a meaningful minority of "
        f"the workforce, and because it is a minority class, the modeling approach specifically "
        f"prioritized correctly identifying at-risk employees (Recall) over raw accuracy — a model "
        f"that simply predicted 'stays' for everyone would look accurate but would be useless for "
        f"retention planning.",
        styles["Body"]
    ))
    img_path = os.path.join(FIGURES, "attrition_distribution.png")
    if os.path.exists(img_path):
        story.append(Image(img_path, width=2.6*inch, height=2.1*inch, hAlign="LEFT"))
    story.append(Spacer(1, 4))

    # ---------------- Top 3 Drivers -----------------------------
    story.append(Paragraph("Top 3 Drivers of Attrition", styles["H1"]))
    story.append(Paragraph(
        "These are the three factors the trained model relies on most heavily to distinguish "
        "employees who are likely to leave from those likely to stay. They represent strong "
        "statistical associations, not proven causes:",
        styles["Body"]
    ))
    for i, feat_label in enumerate(top3_labels, 1):
        story.append(Paragraph(f"{i}. <b>{feat_label}</b>", styles["BulletItem"]))
    story.append(Paragraph(
        "<i>Note: Predictive importance indicates the model finds these variables useful for "
        "prediction; it does not by itself prove that changing one of these factors will directly "
        "reduce attrition, since these factors are also correlated with each other (e.g. income, "
        "job level, and tenure).</i>",
        styles["BodySmall"]
    ))
    img_path = os.path.join(FIGURES, "feature_importance_rf.png")
    if os.path.exists(img_path):
        story.append(Image(img_path, width=4.2*inch, height=4.2*inch, hAlign="CENTER"))

    story.append(PageBreak())

    # ---------------- Department Risk -----------------------------
    story.append(Paragraph("Department Risk", styles["H1"]))
    story.append(Paragraph(
        "Attrition rate and average predicted risk vary meaningfully by department:",
        styles["Body"]
    ))
    dept_table_data = [["Department", "Employees", "Attrition Rate", "Average Predicted Risk"]]
    for _, row in dept_risk.iterrows():
        dept_table_data.append([
            row["Department"],
            f"{int(row['Employees'])}",
            f"{row['Attrition_Rate']*100:.1f}%",
            f"{row['Average_Risk']*100:.1f}%",
        ])
    dept_table = Table(dept_table_data, colWidths=[2.0*inch, 1.2*inch, 1.4*inch, 1.8*inch])
    dept_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a2540")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4fa")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dfe3ee")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(dept_table)
    top_dept = dept_risk.iloc[0]
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"<b>{top_dept['Department']}</b> shows the highest attrition rate "
        f"({top_dept['Attrition_Rate']*100:.1f}%) and the highest average predicted risk "
        f"({top_dept['Average_Risk']*100:.1f}%) of any department, making it the most urgent "
        f"candidate for a targeted retention review.",
        styles["Body"]
    ))

    # ---------------- Employee Risk Profiling -----------------------------
    story.append(Paragraph("Employee Risk Profiling", styles["H1"]))
    story.append(Paragraph(
        "Every employee is scored with the trained model to produce an individual attrition "
        "probability, which is mapped into three risk tiers to support prioritization. These "
        "thresholds are a practical design choice for this analysis, not a universal standard, "
        "and can be adjusted by HR based on capacity to follow up:",
        styles["Body"]
    ))
    risk_table = Table([
        ["Risk Category", "Probability Range", "Suggested HR Action"],
        ["High", "≥ 60%", "Prioritize for manager 1:1 and retention conversation"],
        ["Medium", "30% – 59%", "Monitor; consider proactive engagement"],
        ["Low", "< 30%", "Standard monitoring"],
    ], colWidths=[1.3*inch, 1.5*inch, 3.6*inch])
    risk_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a2540")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4fa")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dfe3ee")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(risk_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"Based on this scoring, <b>{high_risk_count} employees</b> are currently classified High "
        f"risk and <b>{medium_risk_count} employees</b> Medium risk. A detailed, privacy-conscious "
        f"watch list (department, role, income band, satisfaction, tenure, and risk score — no "
        f"names or identifiers) is maintained separately for HR business partners to action.",
        styles["Body"]
    ))

    story.append(PageBreak())

    # ---------------- Key Findings -----------------------------
    story.append(Paragraph("Key Findings", styles["H1"]))
    findings = [
        f"Overall attrition rate is {attrition_rate:.1f}%, concentrated more heavily in some departments and roles than others.",
        "Employees who work overtime leave at a noticeably higher rate than those who do not, one of the most consistent patterns in the data.",
        "Employees who leave tend to be younger and have fewer total years of work experience and years at the company, suggesting risk is concentrated earlier in the employee lifecycle.",
        "Lower monthly income is associated with higher attrition, particularly in lower job levels.",
        "Lower job satisfaction and lower work-life balance scores are both associated with higher attrition rates.",
        f"Sales shows the highest departmental attrition rate; Research & Development is comparatively the most stable.",
    ]
    for f in findings:
        story.append(Paragraph(f"• {f}", styles["BulletItem"]))

    # ---------------- Recommendations -----------------------------
    story.append(Paragraph("Recommendations", styles["H1"]))
    recs = [
        "Review workload and overtime policy, especially in Sales and other high-overtime roles, to address the strongest and most actionable retention signal found.",
        "Benchmark compensation for lower-income and lower job-level employees to ensure competitiveness, since income ranks among the top predictive drivers.",
        "Strengthen onboarding, mentorship, and early-career development for employees in their first few years, since attrition is concentrated among younger and less-tenured staff.",
        "Prioritize the High-risk watch list for proactive manager check-ins, focusing first on the Sales department given its elevated department-level risk.",
        "Track job satisfaction and work-life balance through regular pulse surveys, and equip managers to act on early warning signs.",
    ]
    for r in recs:
        story.append(Paragraph(f"• {r}", styles["BulletItem"]))

    # ---------------- Conclusion -----------------------------
    story.append(Paragraph("Conclusion", styles["H1"]))
    story.append(Paragraph(
        f"Predictive analytics allows HR to shift from reacting to resignations to proactively "
        f"identifying and supporting employees at risk of leaving. The {final_model_name} model "
        f"used in this analysis achieved {final_metrics['Recall']*100:.0f}% recall on employees "
        f"who actually left in the test data, meaning it correctly flagged the large majority of "
        f"genuine attrition cases as at-risk. Used alongside — not instead of — HR judgment, this "
        f"approach can help focus limited retention resources on the employees and departments "
        f"where they will have the greatest impact.",
        styles["Body"]
    ))
    story.append(Paragraph(
        "<i>Limitations: this model reflects statistical association within historical data from "
        "one organization at one point in time. It does not prove causation, may reflect "
        "historical biases in the data, and should support rather than replace HR decision-making. "
        "See the project README for a full discussion of limitations and future improvements.</i>",
        styles["BodySmall"]
    ))

    doc = SimpleDocTemplate(
        OUT_PATH, pagesize=letter,
        leftMargin=0.75*inch, rightMargin=0.75*inch,
        topMargin=0.7*inch, bottomMargin=0.7*inch,
        title="Employee Attrition Analytics — Executive HR Report",
    )
    doc.build(story)
    print(f"Report written to {OUT_PATH}")


if __name__ == "__main__":
    build()
