import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import numpy as np
import os
import urllib.request

# ======================================================
font_path = "/home/pyodide/NotoSansKR.ttf"
font_url = "https://raw.githubusercontent.com/google/fonts/main/ofl/notosanskr/NotoSansKR%5Bwght%5D.ttf"

if not os.path.exists(font_path):
    urllib.request.urlretrieve(font_url, font_path)

fm.fontManager.addfont(font_path)

font_name = fm.FontProperties(fname=font_path).get_name()

plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False

# ======================================================
CSV_PATH = "inbody_dataset.csv"
df = pd.read_csv(CSV_PATH, encoding="utf-8")
df['날짜'] = pd.to_datetime(df['날짜'], errors='coerce')

numeric_columns = [
    '키', '골격근량', '체수분', '단백질',
    '무기질', '체지방', '체중',
    '복부지방률', '내장지방레벨'
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(',', '', regex=False),
        errors='coerce'
    )

df = df.dropna(subset=['날짜'])
df = df.sort_values('날짜').reset_index(drop=True)

# ======================================================
df['BMI'] = df['체중'] / ((df['키'] / 100) ** 2)
df['체지방률'] = df['체지방'] / df['체중'] * 100

df['날짜'] = (df['날짜'] - df['날짜'].iloc[0]).dt.days / 7

# ======================================================
min_gap = 5
def paint(df, columns, axes, positionX, positionY):
    ax = axes[positionX, positionY]
    x = df['날짜']
    y = []
    for column in columns:
        ax.plot(
            x,
            df[column],
            marker='o',
            linewidth=1.5,
            label=column
        )
        y += df[column].values.tolist()

    ax.set_xticks(x)
    ax.set_xticklabels([f"{xi:,.1f}".rstrip("0").rstrip(".") for xi in x], rotation=0, fontsize=8)
    ax.set_xlabel("unit: week")

    ax.figure.canvas.draw()
    y = np.unique(y)
    y_pixels = [
        ax.transData.transform((0, yi))[1]
        for yi in y
    ]
    unique_y = []
    last_pixel = None
    for yi, pixel in zip(y, y_pixels):
        if last_pixel is None or abs(pixel - last_pixel) >= min_gap:
            unique_y.append(yi)
            last_pixel = pixel

    ax.set_yticks(unique_y)
    ax.set_yticklabels([f"{yi:,.2f}".rstrip("0").rstrip(".") for yi in unique_y], fontsize=8)

    ax.legend()
    ax.grid(True, alpha=0.3)

# ======================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10), squeeze=False)
paint(df, ['체중'], axes, 0, 0)
paint(df, ['BMI'], axes, 0, 1)
paint(df, ['복부지방률'], axes, 0, 2)
paint(df, ['골격근량', '체지방'], axes, 1, 0)
paint(df, ['체지방률'], axes, 1, 1)
paint(df, ['내장지방레벨'], axes, 1, 2)

plt.tight_layout(pad=2.0)
plt.savefig('output1.png')


fig, axes = plt.subplots(1, 1, figsize=(5,4), squeeze=False)
paint(df, ['체수분', '단백질', '무기질', '체지방'], axes, 0, 0)

plt.tight_layout()
plt.savefig('output2.png')


correlation_columns = [
    '체중', '골격근량', '체수분', '단백질', '무기질', '체지방', '복부지방률', '내장지방레벨'
]

corr = df[correlation_columns].corr(method='pearson')

plt.figure(figsize=(8, 7))

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5,
    vmin=-1,
    vmax=1
)

plt.title('체성분 변수 간 상관관계')
plt.tight_layout()
plt.savefig('correlation.png')