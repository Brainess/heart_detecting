import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# Ваши данные (без выброса)
data = [2.30613, 1.60842, 1.69638, 2.30588, 2.03146, 2.04565, 1.25997, 2.06388]

# Основные параметры
n = len(data)
mean = np.mean(data)
std = np.std(data, ddof=1)  # стандартное отклонение выборки
sem = std / np.sqrt(n)      # стандартная ошибка

# Уровень доверия
confidence_level = 0.95
alpha = 1 - confidence_level

# t-критическое значение для 95% доверительного интервала
t_critical = stats.t.ppf(1 - alpha/2, df=n-1)

# Границы доверительного интервала
margin_of_error = t_critical * sem
ci_lower = mean - margin_of_error
ci_upper = mean + margin_of_error

print("=== ДОВЕРИТЕЛЬНЫЙ ИНТЕРВАЛ 95% ===")
print(f"Размер выборки: n = {n}")
print(f"Выборочное среднее: {mean:.4f}")
print(f"Стандартное отклонение: {std:.4f}")
print(f"Стандартная ошибка: {sem:.4f}")
print(f"t-критическое значение ({n-1} степеней свободы): {t_critical:.4f}")
print(f"Погрешность: ±{margin_of_error:.4f}")
print(f"Доверительный интервал 95%: [{ci_lower:.4f}, {ci_upper:.4f}]")
print(f"Или: {mean:.4f} ± {margin_of_error:.4f}")