import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import calendar

os.chdir(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv("data/clean_sales.csv")

os.makedirs("charts", exist_ok=True)

print(df.head())


# ==========================================
# Exercise 1: Revenue by Region
# Which region generates the most revenue?
# ==========================================

region_revenue = df.groupby("region")["revenue"].sum().reset_index()

region_revenue = region_revenue.sort_values(
    "revenue", ascending=False
)

# Exercise 5: Seaborn Version
# Seaborn adds background gridlines that make
# it easier to compare revenue across regions.
# This replaces the original matplotlib bar chart.

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))

sns.barplot(
    data=region_revenue,
    x="region",
    y="revenue",
    color="steelblue"
)

plt.title("Total Revenue by Region")
plt.xlabel("Region")
plt.ylabel("Revenue ($)")
plt.tight_layout()

plt.savefig("charts/q1_revenue_by_region.png")
plt.show()
plt.close()

top_revenue_region = region_revenue.iloc[0]["region"]
top_region_revenue = region_revenue.iloc[0]["revenue"]

average_region_revenue = region_revenue["revenue"].mean()

region_above_average = (
    (top_region_revenue - average_region_revenue)
    / average_region_revenue
) * 100

print("\nExercise 1 Results:")

print(f"{top_revenue_region} generated the most revenue, totaling ${top_region_revenue:,.2f}.")

print(f"This was {region_above_average:.2f}% above the average regional revenue.")


# ==========================================
# Exercise 2: Monthly Revenue Trend
# Which month generates the most revenue?
# ==========================================

df["order_date"] = pd.to_datetime(df["order_date"])
df["month"] = df["order_date"].dt.month

monthly_revenue = df.groupby("month")["revenue"].sum()

monthly_revenue = monthly_revenue.reindex(
    range(1, 13), fill_value=0
)

plt.figure(figsize=(10, 5))

plt.plot(
    monthly_revenue.index,
    monthly_revenue.values,
    marker="o",
    color="steelblue"
)

plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")

plt.xticks(
    range(1, 13),
    calendar.month_abbr[1:13]
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("charts/q2_monthly_trend.png")
plt.show()
plt.close()

peak_month = monthly_revenue.idxmax()
peak_revenue = monthly_revenue.max()
average_revenue = monthly_revenue.mean()

percentage_above = (
    (peak_revenue - average_revenue) / average_revenue
) * 100

print("\nExercise 2 Results:")

print(f"The peak month was {calendar.month_name[peak_month]}, generating ${peak_revenue:,.2f} in revenue, which was {percentage_above:.2f}% above the monthly average.")


# ==========================================
# Exercise 3: Order Size Distribution
# What is the typical order value?
# ==========================================

plt.figure(figsize=(8, 5))

plt.hist(
    df["revenue"],
    bins=20,
    color="steelblue",
    edgecolor="black"
)

plt.title("Order Size Distribution")
plt.xlabel("Order Revenue ($)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("charts/q3_order_distribution.png")
plt.show()
plt.close()

mean_order = df["revenue"].mean()
median_order = df["revenue"].median()
skewness = df["revenue"].skew()

print("\nExercise 3 Results:")

print(f"Mean order size: ${mean_order:,.2f}")
print(f"Median order size: ${median_order:,.2f}")
print(f"Skewness: {skewness:.2f}")

if skewness > 0.5:
    distribution = "right-skewed"
    typical_measure = "median"

    print("The distribution is right-skewed, so the median is more representative of a typical order because large orders pull the mean upward.")

elif skewness < -0.5:
    distribution = "left-skewed"
    typical_measure = "median"

    print("The distribution is left-skewed, so the median is more representative of a typical order because small orders pull the mean downward.")

else:
    distribution = "approximately symmetric"
    typical_measure = "mean or median"

    print("The distribution is approximately symmetric, so both the mean and median are reasonable measures of a typical order.")


# ==========================================
# Exercise 4: Custom Business Question
# Which regions rely the most on high-value orders?
# ==========================================

# For this exercise, I have chosen to use a stacked
# bar chart because it allows us to compare the
# percentage of revenue each region generates
# from regular orders and high-value orders.

# High-value orders are defined as orders at or
# above the 75th percentile of order revenue.

high_value_threshold = df["revenue"].quantile(0.75)

df["order_type"] = "Regular Orders"

df.loc[
    df["revenue"] >= high_value_threshold,
    "order_type"
] = "High-Value Orders"

region_orders = df.groupby(
    ["region", "order_type"]
)["revenue"].sum().unstack(fill_value=0)

region_orders = region_orders.reindex(
    columns=["Regular Orders", "High-Value Orders"],
    fill_value=0
)

region_percentages = region_orders.div(
    region_orders.sum(axis=1), axis=0
) * 100

region_percentages = region_percentages.sort_values(
    "High-Value Orders", ascending=False
)

region_percentages.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5),
    color=["steelblue", "seagreen"]
)

plt.title("Revenue Dependence on High-Value Orders")
plt.xlabel("Region")
plt.ylabel("Percentage of Total Revenue (%)")
plt.xticks(rotation=0)
plt.legend(title="Order Type")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("charts/q4_custom.png")
plt.show()
plt.close()

top_region = region_percentages["High-Value Orders"].idxmax()

top_percentage = region_percentages["High-Value Orders"].max()

print("\nExercise 4 Results:")

print(f"High-value order threshold: ${high_value_threshold:,.2f}")

print(f"{top_region} relies the most on high-value orders, generating {top_percentage:.2f}% of its revenue from them.")

# North relies the most on high-value orders, generating
# 81.06% of its total revenue from orders valued at
# $432.00 or more. This suggests that North is highly
# dependent on larger customer purchases.

# ==========================================
# Exercise 5: Seaborn Version
# ==========================================

# COMPLETE: I replaced the original matplotlib bar
# chart in Exercise 1 with a Seaborn bar chart.
#
# Seaborn provides background gridlines through
# its whitegrid theme, making it easier to compare
# revenue across regions. It also provides a clean
# and professional appearance.


# ==========================================
# Exercise 6: Multiple Aggregations
# Which region has the most orders and the
# highest average order value?
# ==========================================

region_summary = df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    order_count=("revenue", "size")
).reset_index()

region_summary["average_order_value"] = (
    region_summary["total_revenue"] /
    region_summary["order_count"]
)

print("\nExercise 6 Results:")

print(region_summary)

most_orders = region_summary.loc[
    region_summary["order_count"].idxmax()
]

highest_average = region_summary.loc[
    region_summary["average_order_value"].idxmax()
]

print(f"The region with the most orders is {most_orders['region']} with {most_orders['order_count']} orders.")

print(f"The region with the highest average order value is {highest_average['region']} with an average of ${highest_average['average_order_value']:,.2f}.")

# The South region has the most orders with 1,465 orders.
# The North region has the highest average order value
# at $454.00 per order.


# ==========================================
# Exercise 7: Notebook Tidy-Up
# ==========================================

# COMPLETE: I added section comment blocks before
# each exercise and included the business question
# being answered. This makes the Python file more
# organized and easier to understand.


# ==========================================
# Self-Assessment Reflection
# ==========================================

# Question 1:
# I believe my four charts clearly communicate their
# main findings because they include descriptive
# titles, labeled axes, and appropriate chart types.
# The bar chart makes regional comparisons easy,
# while the line chart shows changes in revenue
# throughout the year. The histogram shows the
# distribution of order sizes, and the stacked bar
# chart makes it easy to compare each region's
# dependence on high-value orders.


# Question 2:
# The following findings use numerical results
# and provide context for each business question.

print("\nSelf-Assessment Question 2:")

print(f"Q1: The {top_revenue_region} region generated ${top_region_revenue:,.2f} in revenue, which was {region_above_average:.2f}% above the average regional revenue.")

print(f"Q2: {calendar.month_name[peak_month]} was the highest-performing month, generating ${peak_revenue:,.2f} in revenue, which was {percentage_above:.2f}% above the monthly average.")

print(f"Q3: The mean order value was ${mean_order:,.2f}, compared to a median of ${median_order:,.2f}. The distribution was {distribution}, making the {typical_measure} appropriate for representing a typical order.")

# Q1: The South region generated $605,454.95 in revenue,
# which was 28.61% above the average regional revenue.

# Q2: December was the highest-performing month,
# generating $199,684.11 in revenue, which was
# 26.48% above the monthly average.

# Q3: The mean order value was $409.32, compared to
# a median of $144.99. The distribution was right-skewed,
# with a skewness of 6.25. The median is more representative
# of a typical order because large orders pull the mean upward.


# Question 3:
# The most challenging part of this lab was determining
# which chart types were most appropriate for each
# business question. I also found that calculating
# percentages and interpreting the distribution of
# order values required additional attention. This lab
# helped me better understand how to transform data
# into meaningful visualizations and communicate
# findings that can support business decisions.
# These skills will be useful when completing the
# capstone project.


print("\nLab 15 Complete!")
print("All four charts have been saved in the charts folder.")