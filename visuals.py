import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_matrix(corr_matrix, filename="regional_correlation_matrix.png"):
    plt.figure(figsize=(18, 14))

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        square=True,
        annot_kws={"size": 8}
    )

    plt.title("Regional Correlation Matrix of Daily Alert Duration", fontsize=16)

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()