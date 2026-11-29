"""Three EDA figures, drawn from the TRAINING split only."""
import matplotlib
matplotlib.use("Agg")  # no display needed when run as a script
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def make_eda_figures(train_sdf, out_dir):
    eda_df = train_sdf.toPandas()
    sns.set_theme(style="whitegrid")

    # Figure 1: churn rate by contract type
    contract_churn = pd.crosstab(eda_df["Contract"], eda_df["Churn"], normalize="index") * 100
    plt.figure(figsize=(7, 5))
    ax = contract_churn["Yes"].plot(
        kind="bar", color=["lightpink", "lightgreen", "lightblue"], edgecolor="black"
    )
    plt.title("Figure 1: Churn Rate (%) by Contract Type (Training Set)")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=0)
    plt.ylim(0, 55)
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=0)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig1_churn_by_contract.png", dpi=300)
    plt.close()

    # Figure 2: tenure by churn status
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=eda_df, x="Churn", y="tenure", hue="Churn",
                palette=["salmon", "yellow"], legend=False)
    plt.title("Figure 2: Customer Tenure (Months) by Churn Status (Training Set)")
    plt.xlabel("Churn Status")
    plt.ylabel("Tenure (Months)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_tenure_by_churn.png", dpi=300)
    plt.close()

    # Figure 3: monthly charges distribution by churn status
    plt.figure(figsize=(7, 5))
    sns.histplot(data=eda_df, x="MonthlyCharges", hue="Churn", kde=True, bins=30,
                 palette=["skyblue", "purple"])
    plt.title("Figure 3: Monthly Charges Distribution by Churn Status (Training Set)")
    plt.xlabel("Monthly Charges ($)")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig3_monthly_charges_by_churn.png", dpi=300)
    plt.close()
