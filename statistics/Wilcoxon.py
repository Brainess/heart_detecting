# Парный тест Уилкоксона (Wilcoxon signed-rank test) + эффект
import numpy as np
from scipy import stats

# ваши парные данные
x = np.array([5.18425, 6.1396, 6.45116, 6.13628, 4.76041])   # группа A (до/условие 1)
y = np.array([2.87812, 4.53118, 4.75478, 3.8304, 2.72895])     # группа B (после/условие 2)

# проверяем, что данные парные
if len(x) != len(y):
    raise ValueError("Размеры выборок должны быть одинаковыми для парного теста")

n_pairs = len(x)

# парный тест Уилкоксона
res = stats.wilcoxon(x, y, alternative='two-sided', method='exact')

# вычисляем эффект (matched rank biserial correlation)
# r_rb = 1 - 2W / (n(n+1)/2), где W - статистика теста
W = res.statistic
max_possible_rank = n_pairs * (n_pairs + 1) / 2
r_rb = 1 - (2 * W) / max_possible_rank

print("=== ПАРНЫЙ ТЕСТ УИЛКОКСОНА ===")
print(f"Количество пар: n = {n_pairs}")
print(f"W = {W:.3f}, p = {res.pvalue:.4f}")
print(f"Matched rank-biserial correlation = {r_rb:.4f}")
print(f"Медианы: median(x) = {np.median(x):.3f}, median(y) = {np.median(y):.3f}")

# Анализ разностей
differences = y - x  # y - x для направления эффекта
print(f"\nРазности (y - x): {differences}")
print(f"Медиана разностей: {np.median(differences):.3f}")
print(f"Процент положительных разностей: {np.mean(differences > 0) * 100:.1f}%")

# Дополнительная информация о направлении эффекта
print(f"\n=== НАПРАВЛЕНИЕ ЭФФЕКТА ===")
if r_rb > 0:
    print("Эффект указывает на то, что значения в группе Y имеют тенденцию быть БОЛЬШЕ, чем в группе X")
else:
    print("Эффект указывает на то, что значения в группе Y имеют тенденцию быть МЕНЬШЕ, чем в группе X")

# Односторонние тесты для дополнительной информации
try:
    res_less = stats.wilcoxon(x, y, alternative='less', method='exact')
    res_greater = stats.wilcoxon(x, y, alternative='greater', method='exact')
    print(f"\nОдносторонние тесты:")
    print(f"p (x < y): {res_greater.pvalue:.4f}")
    print(f"p (x > y): {res_less.pvalue:.4f}")
except:
    pass