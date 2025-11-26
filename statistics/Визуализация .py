import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import numpy as np
from scipy.stats import norm

# Ваши данные
data = [2.30613, 1.60842, 1.69638, 2.30588, 2.03146, 2.04565, 1.25997, 2.06388, 0.8682]

# Описательная статистика
print("=== ОПИСАТЕЛЬНАЯ СТАТИСТИКА ===")
print(f"Размер выборки (n): {len(data)}")
print(f"Среднее: {np.mean(data):.3f}")
print(f"Медиана: {np.median(data):.3f}")
print(f"Стандартное отклонение: {np.std(data):.3f}")
print(f"Стандартная ошибка: {stats.sem(data):.3f}")
print(f"Дисперсия: {np.var(data):.3f}")
print(f"Минимум: {np.min(data):.3f}")
print(f"Максимум: {np.max(data):.3f}")
print(f"Первый квартиль (Q1): {np.percentile(data, 25):.3f}")
print(f"Третий квартиль (Q3): {np.percentile(data, 75):.3f}")

# Проверка на выбросы по правилу 1.5*IQR
Q1 = np.percentile(data, 25)
Q3 = np.percentile(data, 75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = [x for x in data if x < lower_bound or x > upper_bound]
print(f"\nВыбросы (по правилу 1.5*IQR): {outliers}")

# Тест Шапиро-Уилка
shapiro_stat, shapiro_p = stats.shapiro(data)
print(f"\n=== ТЕСТ НА НОРМАЛЬНОСТЬ ===")
print(f"Тест Шапиро-Уилка: W = {shapiro_stat:.3f}, p = {shapiro_p:.3f}")
if shapiro_p > 0.05:
    print("Нормальность не отвергается (p > 0.05)")
else:
    print("Распределение не нормальное (p < 0.05)")

# Создаем фигуру с тремя subplots
plt.figure(figsize=(15, 5))

# 1. Boxplot
plt.subplot(1, 3, 1)
sns.boxplot(y=data)
plt.title("Boxplot")
plt.ylabel("Значения")

# 2. Гистограмма с кривой нормального распределения
# Улучшенная гистограмма с кривой нормального распределения
plt.subplot(1, 3, 2)

# Более красивая гистограмма
sns.histplot(data, kde=True,
             color='steelblue',            # Приятный синий цвет
             alpha=0.7,                    # Полупрозрачность
             edgecolor='black',            # Черные границы столбцов
             linewidth=0.5,                # Тонкая линия границ
             bins=5,                       # Оптимальное число столбцов для n=9
             stat='density')               # Нормировка для сравнения с нормальным распределением

# Добавляем теоретическую нормальную кривую для сравнения
xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 100)
p = norm.pdf(x, np.mean(data), np.std(data))
plt.plot(x, p, 'r--', linewidth=2, label='Нормальное распределение')

# Улучшаем оформление
plt.title("Гистограмма распределения", fontsize=12, fontweight='bold')
plt.xlabel("Значения", fontsize=10)
plt.ylabel("Плотность", fontsize=10)
plt.grid(True, alpha=0.3)                  # Светлая сетка
plt.legend(fontsize=9)                     # Легенда для кривых

# Убираем верхние и правые границы
sns.despine()

# 3. Q-Q plot
plt.subplot(1, 3, 3)
stats.probplot(data, dist="norm", plot=plt)
plt.title("Q-Q Plot (проверка нормальности)")

# Убедитесь, что все элементы помещаются
plt.tight_layout()

# КРИТИЧЕСКИ ВАЖНАЯ СТРОКА - показывает графики
plt.show()