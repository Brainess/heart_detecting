# Mann-Whitney U — двухсторонний, плюс эффект (rank-biserial)
import numpy as np
from scipy import stats

# вставьте свои данные
x = np.array([2.30613, 1.60842, 1.69638, 2.30588, 2.03146])   # группа A
y = np.array([2.04565, 1.25997, 2.06388, 0.8682])   # группа B

n1, n2 = len(x), len(y)

# попытка точного вычисления p-value (scipy >= ~1.7)
try:
    res = stats.mannwhitneyu(x, y, alternative='two-sided', method='exact')
except TypeError:
    # старая версия scipy: нет аргумента method
    res = stats.mannwhitneyu(x, y, alternative='two-sided')
# except ValueError:
#     # возможны проблемы при слишком большим/маленьких n для exact; fallback
#     res = stats.mannwhitneyu(x, y, alternative='two-sided', method='asymptotic')

U = res.statistic
p = res.pvalue

# rank-biserial effect size: r_rb = 1 - 2U/(n1*n2)
r_rb = 1.0 - 2.0 * U / (n1 * n2)

print(f"n1={n1}, n2={n2}")
print(f"U = {U:.3f}, p = {p:.4g}")
print(f"Rank-biserial effect size = {r_rb:.4f}")
print(f"medians: median(x)={np.median(x):.3f}, median(y)={np.median(y):.3f}")

# опционально: проверить односторонние альтернативы
# res_less = stats.mannwhitneyu(x, y, alternative='less', method='exact' if 'method' in res._fields else None)
# res_greater = stats.mannwhitneyu(x, y, alternative='greater', method='exact' if 'method' in res._fields else None)
