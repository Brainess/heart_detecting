from scipy.stats import shapiro

data = [2.30613, 1.60842, 1.69638, 2.30588, 2.03146, 2.04565, 1.25997, 2.06388, 0.8682]

stat, p = shapiro(data)
print(f"W = {stat:.3f}, "
      f"p = {p:.3f}"
      )

if p > 0.05:
    print("Нормальное распределение (не отвергаем H0)")
else:
    print(f"Не нормальное распределение (отвергаем H0)")
