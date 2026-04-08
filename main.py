import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


# ==============================
# 1. 載入資料
# ==============================
url = "https://drive.google.com/uc?export=download&id=1O4M7GXDy0yUrYMwgWeazYL8c-iLjoLcN"
df = pd.read_csv(url)


# ==============================
# 2. 資料前處理
# ==============================
# 將日期轉為 datetime 格式
df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")

# 建立年份欄位（之後分析可用）
df["year"] = df["date"].dt.year

# 建立價格分級欄位（只用於視覺化，不用於模型）
df["price_level"] = pd.qcut(df["price"], q=3, labels=["Low", "Medium", "High"])


# ==============================
# 3. 基本資料檢查
# ==============================
print("\n=== 資料前五筆 ===")
print(df.head())

print("\n=== 資料欄位資訊 ===")
print(df.info())

print("\n=== 數值統計摘要 ===")
print(df.describe())


# ==============================
# 4. 視覺化分析
# ==============================
# 4-1 居住面積 vs 房價
plt.figure(figsize=(6, 4))
plt.scatter(df["sqft_living"], df["price"], alpha=0.4)
plt.xlabel("Sqft Living")
plt.ylabel("Price")
plt.title("Living Area vs Price")
plt.tight_layout()
plt.show()

# 4-2 房屋品質 grade vs 房價
plt.figure(figsize=(6, 4))
plt.scatter(df["grade"], df["price"], alpha=0.4)
plt.xlabel("Grade")
plt.ylabel("Price")
plt.title("Grade vs Price")
plt.tight_layout()
plt.show()

# 4-3 相關係數熱圖
plt.figure(figsize=(10, 8))
correlation = df.drop(columns=["date", "price_level"]).corr(numeric_only=True)
sns.heatmap(correlation, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# 4-4 地理位置與價格分布
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="long",
    y="lat",
    hue="price_level",
    alpha=0.5,
    s=20
)
plt.title("Location vs Price Level")
plt.tight_layout()
plt.show()


# ==============================
# 5. 建立模型資料
# ==============================
# 不將 price、price_level、date 放入模型
X = df.drop(columns=["price", "price_level", "date"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 6. Linear Regression
# ==============================
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_pred = linear_model.predict(X_test)
linear_r2 = r2_score(y_test, linear_pred)

print("\n=== Linear Regression ===")
print(f"R2: {linear_r2:.3f}")

linear_importance = pd.DataFrame({
    "feature": X.columns,
    "coef": linear_model.coef_
}).sort_values(by="coef", ascending=False)

print("\n=== Linear Regression 變數影響 ===")
print(linear_importance.head(10))


# ==============================
# 7. Random Forest
# ==============================
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)

print("\n=== Random Forest ===")
print(f"R2: {rf_r2:.3f}")

rf_importance = pd.DataFrame({
    "feature": X.columns,
    "importance": rf_model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\n=== Random Forest 重要變數 ===")
print(rf_importance.head(10))


# ==============================
# 8. 預測結果視覺化
# ==============================
plt.figure(figsize=(6, 4))
plt.scatter(y_test, rf_pred, alpha=0.5)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Random Forest: Actual vs Predicted")
plt.tight_layout()
plt.show()


# ==============================
# 9. 最貴郵遞區號分析
# ==============================
top_zip = df.groupby("zipcode")["price"].mean().sort_values(ascending=False)

print("\n=== 平均房價最高的前 10 個 zipcode ===")
print(top_zip.head(10))

plt.figure(figsize=(8, 4))
top_zip.head(10).plot(kind="bar")
plt.title("Top 10 Most Expensive Zipcodes")
plt.ylabel("Average Price")
plt.tight_layout()
plt.show()


# ==============================
# 10. 專案結論輸出
# ==============================
print("\n=== 專案結論 ===")
print("1. 房屋品質（grade）是最重要的影響因素之一。")
print("2. 地點（lat、long、zipcode）對房價有明顯影響。")
print("3. Random Forest 的表現優於 Linear Regression。")
print(f"4. Random Forest 最終 R2 為 {rf_r2:.3f}。")
