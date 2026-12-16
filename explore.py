import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from features import CarFeatures
from train import read_data
from pricing import ROOT


def main():
    cars, prices = read_data()
    data = CarFeatures().fit_transform(cars, prices).assign(price=prices)
    data["milage"] /= 1000
    data = data.loc[data["price"] <= 150_000].rename(columns={
        "age": "Age (years)", "milage": "Mileage (1,000 mi)", "price": "Price ($)",
        "fuel_type": "Fuel type", "brand_segment": "Out-of-fold price segment",
    })
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for axis, feature in zip(axes[0], ["Age (years)", "Mileage (1,000 mi)"]):
        data.plot.scatter(x=feature, y="Price ($)", alpha=0.3, ax=axis)
    axes[1, 0].hist(data["Price ($)"], bins=50, color="steelblue")
    axes[1, 0].set(xlabel="Price ($)", ylabel="Listings", title="Price distribution")
    sns.heatmap(data[["Age (years)", "Mileage (1,000 mi)", "Price ($)"]].corr(),
                annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1, 1])
    axes[1, 1].set_title("Correlation")
    fig.suptitle("Used car listings up to $150,000")
    fig.savefig(docs / "listing_overview.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    for axis, feature in zip(axes, ["Fuel type", "Out-of-fold price segment"]):
        sns.boxplot(data=data, x="Price ($)", y=feature, ax=axis)
    fig.suptitle("Used car prices by fuel and segment, up to $150,000")
    fig.savefig(docs / "price_boxplots.png", dpi=150)
    plt.close(fig)
    print(f"Saved listing_overview.png and price_boxplots.png in {docs}")


if __name__ == "__main__":
    main()
