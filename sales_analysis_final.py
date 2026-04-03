# CELL 1 - Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PART 1: NumPy Operations
# ============================================================

# CELL 2 - Load CSV and convert Sales_Amount to NumPy array
df = pd.read_csv("sales_data.csv")
sales = df["Sales_Amount"].to_numpy()
print("Sales Array (first 5):", sales[:5])

# CELL 3 - Mean, Median, Standard Deviation
print("Mean   :", np.mean(sales))
print("Median :", np.median(sales))
print("Std Dev:", np.std(sales))

# CELL 4 - Normalize Sales (0 to 1)
normalized = (sales - sales.min()) / (sales.max() - sales.min())
print("Normalized (first 5):", normalized[:5])

# CELL 5 - Top 3 Highest Sales and Their Indices
top3_idx = np.argsort(sales)[-3:][::-1]
print("Top 3 Sales Values:", sales[top3_idx])
print("Their Indices     :", top3_idx)

# CELL 6 - NumPy Mean vs Pandas Mean
print("NumPy  Mean:", np.mean(sales))
print("Pandas Mean:", df["Sales_Amount"].mean())
# Both give the same result.
# NumPy works on arrays directly. Pandas skips NaN by default.


# ============================================================
# PART 2: Data Loading & Inspection
# ============================================================

# CELL 7 - Load Dataset
df = pd.read_csv("sales_data.csv")
print("Shape:", df.shape)

# CELL 8 - First 5 and Last 5 Rows
print(df.head())
print(df.tail())

# CELL 9 - Info and Describe
df.info()
print(df.describe())


# ============================================================
# PART 3: Data Cleaning
# ============================================================

# CELL 10 - Convert Sale_Date to datetime
df["Sale_Date"] = pd.to_datetime(df["Sale_Date"])
print(df["Sale_Date"].dtype)

# CELL 11 - Handle Missing Values
df["Sales_Amount"] = df["Sales_Amount"].fillna(df["Sales_Amount"].mean())
df["Product_Category"] = df["Product_Category"].fillna("Unknown")
df["Region"] = df["Region"].fillna("Unknown")
df["Sales_Rep"] = df["Sales_Rep"].fillna("Unknown")
print("Missing values:\n", df.isnull().sum())

# CELL 12 - Remove Duplicate Rows
df = df.drop_duplicates()
print("Rows after removing duplicates:", len(df))


# ============================================================
# PART 4: Data Analysis
# ============================================================

# CELL 13 - Total Sales
print("Total Sales Amount:", df["Sales_Amount"].sum())

# CELL 14 - Sales by Product Category
by_product = df.groupby("Product_Category")["Sales_Amount"].sum().sort_values(ascending=False)
print(by_product)

# CELL 15 - Sales by Region
by_region = df.groupby("Region")["Sales_Amount"].sum().sort_values(ascending=False)
print(by_region)

# CELL 16 - Best-Selling Product and Lowest Region
print("Best-Selling Product :", by_product.idxmax())
print("Lowest-Performing Region:", by_region.idxmin())

# CELL 17 - Average Sales per Product Category
avg_sales = df.groupby("Product_Category")["Sales_Amount"].mean()
print(avg_sales)


# ============================================================
# PART 5: Visualization (Matplotlib)
# ============================================================

# CELL 18 - Bar Chart: Sales by Product Category
by_product.plot(kind="bar", color="steelblue", title="Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Sales Amount")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("bar_chart.png")
plt.show()

# CELL 19 - Pie Chart: Sales by Region
by_region.plot(kind="pie", autopct="%1.1f%%", title="Sales by Region")
plt.ylabel("")
plt.tight_layout()
plt.savefig("pie_chart.png")
plt.show()

# CELL 20 - Line Chart: Sales Over Time (by Sale_Date)
sales_over_time = df.groupby("Sale_Date")["Sales_Amount"].sum()
sales_over_time.plot(kind="line", color="green", title="Sales Over Time")
plt.xlabel("Sale Date")
plt.ylabel("Sales Amount")
plt.grid(True)
plt.tight_layout()
plt.show()

# CELL 21 - Subplots: Bar + Pie together
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

by_product.plot(kind="bar", ax=ax1, color="steelblue", title="Sales by Product Category")
ax1.set_xlabel("Product Category")
ax1.set_ylabel("Sales Amount")
ax1.grid(axis="y")

by_region.plot(kind="pie", ax=ax2, autopct="%1.1f%%", title="Sales by Region")
ax2.set_ylabel("")

plt.tight_layout()
plt.savefig("subplots.png")
plt.show()


# ============================================================
# PART 6: Time-Based Analysis
# ============================================================

# CELL 22 - Extract Month and Day from Sale_Date
df["Month"] = df["Sale_Date"].dt.month
df["Day"]   = df["Sale_Date"].dt.day
print(df[["Sale_Date", "Month", "Day"]].head())

# CELL 23 - Monthly Sales
monthly_sales = df.groupby("Month")["Sales_Amount"].sum()
print(monthly_sales)

# CELL 24 - Month with Highest Sales
print("Month with Highest Sales:", monthly_sales.idxmax())

# CELL 25 - Monthly Sales Trend Plot
monthly_sales.plot(kind="line", marker="o", color="red", title="Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales Amount")
plt.grid(True)
plt.tight_layout()
plt.savefig("monthly_trend.png")
plt.show()


# ============================================================
# PART 7: Save Output
# ============================================================

# CELL 26 - Save Cleaned Dataset
df.to_csv("cleaned_sales.csv", index=False)
print("Saved: cleaned_sales.csv")
print("Saved: bar_chart.png, pie_chart.png, subplots.png, monthly_trend.png")
