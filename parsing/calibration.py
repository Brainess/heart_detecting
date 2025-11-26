import os
import shutil
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy import stats

np.set_printoptions(threshold=sys.maxsize)


# функция для просмотра изображения
def viewImage(image_for_view, name_of_window):
    cv2.namedWindow(name_of_window, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(name_of_window, image_for_view)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# функция для определения УФ/синего в паре кадров
def UV_or_blue(frame_1, frame_2):
    if np.sum(frame_2) / np.sum(frame_1) > 1:
        # frame_uv = frame_2
        # frame_blue = frame_1
        frame_1_UV = True
    else:
        # frame_uv = frame_1
        # frame_blue = frame_2
        frame_1_UV = False
    return frame_1_UV


# функция для получения цвета графика по длине волны
def wavelength_to_rgb(wavelength):
    """Converts a wavelength in nanometers to an approximate RGB color."""
    wavelength = float(wavelength)
    if 380 <= wavelength <= 440:
        R = -(wavelength - 440) / (440 - 380)
        G = 0.0
        B = 1.0
    elif 440 <= wavelength <= 490:
        R = 0.0
        G = (wavelength - 440) / (490 - 440)
        B = 1.0
    elif 490 <= wavelength <= 510:
        R = 0.0
        G = 1.0
        B = -(wavelength - 510) / (510 - 490)
    elif 510 <= wavelength <= 580:
        R = (wavelength - 510) / (580 - 510)
        G = 1.0
        B = 0.0
    elif 580 <= wavelength <= 645:
        R = 1.0
        G = -(wavelength - 645) / (645 - 580)
        B = 0.0
    elif 645 <= wavelength <= 780:
        R = 1.0
        G = 0.0
        B = 0.0
    else:
        R = 0.0
        G = 0.0
        B = 0.0
    return R, G, B


# функция для построения и сохранения графика
def graph_for_3(x1: list, y1: list, err1: list, y2: list, err2: list, y3: list, err3: list,
                graph_dir: os.getcwd(), name_of_graph: str = 'noname_graph', name_buffer: str = 'noname_buffer'):
    fig, ax1 = plt.subplots(figsize=(10, 6))

    wavelength_1 = 405
    wavelength_1_str = '{405}'
    R1, G1, B1 = wavelength_to_rgb(wavelength_1)

    wavelength_2 = 473
    wavelength_2_str = '{473}'
    R2, G2, B2 = wavelength_to_rgb(wavelength_2)

    wavelength_3 = 525
    R3, G3, B3 = wavelength_to_rgb(wavelength_3)

    ax1.errorbar(x1, y1, yerr=err1, fmt='o-', ecolor=(R1, G1, B1), elinewidth=0.5, capsize=5, capthick=2,
                 label=f'$F_{wavelength_1_str}$', color=(R1, G1, B1))
    ax1.errorbar(x1, y2, yerr=err2, fmt='o-', ecolor=(R2, G2, B2), elinewidth=0.5, capsize=5, capthick=2,
                 label=f'$F_{wavelength_2_str}$', color=(R2, G2, B2))
    ax1.set_ylabel('Fluorescence signal')
    ax1.set_xlabel(f'{name_buffer}')
    # ax1.xaxis.set_major_locator(MaxNLocator(5))
    ax1.grid(which='major', axis='y', linestyle='')

    ax2 = ax1.twinx()
    ax2.errorbar(x1, y3, yerr=err3, fmt='o-', ecolor=(R3, G3, B3), elinewidth=0.5, capsize=5, capthick=2,
                 label=f'Ratio $F_{wavelength_2_str}/F_{wavelength_1_str}$', color=(R3, G3, B3))
    ax2.set_ylabel('Ratio signal')
    ax2.yaxis.set_major_locator(MaxNLocator(24))
    ax2.grid(True)

    fig.suptitle(f'{name_of_graph}')  # Заголовок для всей фигуры
    fig.legend(fontsize=14, loc="upper right", bbox_to_anchor=(1, 1))  # легенда для всей фигуры

    # Настройка общего вида
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, f'{name_of_graph}.png'))


# функция для flat field correction
def ffc(image, uv_check):
    current_directory = os.getcwd()
    ff_folder = r'F:\CardioExp\Калибровка белка\flat field\average'
    os.chdir(ff_folder)
    if uv_check:
        calibration = cv2.imread('uv.tif', cv2.IMREAD_UNCHANGED)
    else:
        calibration = cv2.imread('blue.tif', cv2.IMREAD_UNCHANGED)
    calibration_blur = cv2.medianBlur(calibration, 5)
    calibration_normed = (calibration_blur / np.max(calibration_blur)).astype(np.float32)
    os.chdir(current_directory)
    return (image / calibration_normed).astype(np.uint16)


# функция для создания директорий
def folders_creation(folder_directory):
    # создадим директории обработки
    blue_dir = fr'{folder_directory}\Blue'
    if os.path.exists(blue_dir):
        shutil.rmtree(blue_dir)
        os.makedirs('Blue', exist_ok=True)  # exist_ok=True предотвращает ошибку, если папка уже существует
    else:
        os.makedirs('Blue', exist_ok=True)

    uv_dir = fr'{folder_directory}\UV'
    if os.path.exists(uv_dir):
        shutil.rmtree(uv_dir)
        os.makedirs('UV', exist_ok=True)
    else:
        os.makedirs('UV', exist_ok=True)

    ratio_dir = fr'{folder_directory}\Mean_Ratio'
    if os.path.exists(ratio_dir):
        shutil.rmtree(ratio_dir)
        os.makedirs('Mean_Ratio', exist_ok=True)
    else:
        os.makedirs('Mean_Ratio', exist_ok=True)

    media_dir = fr'{folder_directory}\Media'
    if os.path.exists(media_dir):
        shutil.rmtree(media_dir)
        os.makedirs('Media', exist_ok=True)
    else:
        os.makedirs('Media', exist_ok=True)

    os.makedirs('Raw', exist_ok=True)
    raw_dir = fr'{folder_directory}\Raw'
    return raw_dir, blue_dir, uv_dir, ratio_dir, media_dir


# функция для расчёта усреднённого ratio-сигнала внутри присоски
def ratio_of_mean_channels(images_directory, averaging: int = 10, inversion: int = 0):
    os.chdir(images_directory)

    files = os.listdir()

    # создадим директории обработки
    raw_dir, blue_dir, uv_dir, ratio_dir, media_dir = folders_creation(images_directory)

    for file in files:
        image_path = os.path.join(images_directory, file)
        if not os.path.isdir(image_path):
            shutil.move(file, raw_dir)

    # перейдём в папку с кадрами
    os.chdir(raw_dir)

    # получаем список кадров, полученных от мыши
    images = os.listdir()

    # найдём первый кадр в УФ (frame_1_UV_check проверяет, что первый кадр в массиве является УФ)
    image0 = cv2.imread(images[0], cv2.IMREAD_UNCHANGED)
    image1 = cv2.imread(images[1], cv2.IMREAD_UNCHANGED)
    frame_1_UV_check = UV_or_blue(image0, image1)

    # сделаем срезы кадров УФ и синего
    if frame_1_UV_check:
        slice_UV = images[::2]
        slice_blue = images[1::2]
    else:
        slice_UV = images[1::2]
        slice_blue = images[::2]

    frame1_blue = cv2.imread(slice_blue[0], cv2.IMREAD_UNCHANGED).astype(np.uint16)

    # получим центр и радиус отверстия присоски
    height, width = frame1_blue.shape[:2]  # Получаем высоту и ширину изображения
    center_x = width // 2  # Целочисленное деление, чтобы получить целое число
    center_y = height // 2
    center = (np.uint16(center_x), np.uint16(center_y))
    radius = min(height, width)

    n = 0.1  # множитель для радиуса

    # для отчёта посмотрим, какую область вырезаем
    os.chdir(media_dir)
    try:
        cv2.imwrite(f'Crop_with_ffc.tif', cv2.rectangle(ffc(frame1_blue, False),
                                                        pt1=(center[0] - int(n * radius), center[1] - int(n * radius)),
                                                        pt2=(center[0] + int(n * radius), center[1] + int(n * radius)),
                                                        color=(0, 0, 255), thickness=10))
    except:
        print('Проблемы с записью:')
        raise
    os.chdir(raw_dir)

    intense_uv = []
    intense_blue = []
    intense_ratio = []

    electronic_noise = 2400

    for i in range(0, int(len(images) / 2), averaging):
        images_uv = []
        images_blue = []

        if i + averaging > len(slice_UV):
            break
        # берём m-е усреднение
        for m in range(i, i + averaging):
            image_uv = ffc(cv2.imread(slice_UV[m], cv2.IMREAD_UNCHANGED), True) - electronic_noise

            image_blue = ffc(cv2.imread(slice_blue[m], cv2.IMREAD_UNCHANGED), False) - electronic_noise

            # UV
            shutil.copy(slice_UV[m], uv_dir)
            frame_uv_cropped = image_uv[center[0] - int(n * radius):center[0] + int(n * radius),
                                        center[1] - int(n * radius):center[1] + int(n * radius)]
            images_uv.append(frame_uv_cropped)

            # Blue
            shutil.copy(slice_blue[m], blue_dir)
            frame_blue_cropped = image_blue[center[0] - int(n * radius):center[0] + int(n * radius),
                                            center[1] - int(n * radius):center[1] + int(n * radius)]
            images_blue.append(frame_blue_cropped)

        mean_uv = np.mean(images_uv, axis=0).astype(np.float32)
        intense_uv.append(np.sum(mean_uv))
        mean_blue = np.mean(images_blue, axis=0).astype(np.float32)
        intense_blue.append(np.sum(mean_blue))

        if inversion:
            frame_ratio = (mean_uv / mean_blue).astype(np.float32)
        else:
            frame_ratio = (mean_blue / mean_uv).astype(np.float32)
        intense_ratio.append(frame_ratio.mean(axis=0).mean())

        os.chdir(ratio_dir)
        try:
            cv2.imwrite(f'{i + averaging}.tif', frame_ratio)
        except:
            print('Проблемы с записью:')
            raise
        os.chdir(raw_dir)
    if inversion:
        return np.mean(intense_blue), np.mean(intense_uv), np.mean(intense_ratio)
    else:
        return np.mean(intense_uv), np.mean(intense_blue), np.mean(intense_ratio)


# функция для построения статистического ratio
def statistical_ratio(buffer_value_path, average: int = 10, inversion: int = 0):
    uv = []
    blue = []
    ratio = []
    for measurement in os.listdir(buffer_value_path):
        ratio_path = os.path.join(buffer_value_path, measurement)
        uv_channel, blue_channel, ratio_channel = ratio_of_mean_channels(ratio_path, average, inversion)
        uv.append(uv_channel)
        blue.append(blue_channel)
        ratio.append(ratio_channel)
    return np.mean(uv), stats.sem(uv), np.mean(blue), stats.sem(blue), np.mean(ratio), stats.sem(ratio)


# определяем, где находится эпизод калибровки
episode_directory = os.getcwd()

# определяем, по какому количеству кадров будем усреднять
average_count = int(input('Введите количество кадров для усреднения в каждой ячейке:\n'))

# спросим какой белок мы парсим
name_of_protein = str(input(f'Какой белок мы смотрим в буффере?\n'))

# получаем буфферы в эпизоде
buffers = os.listdir()
buffers[:] = [b for b in buffers if b != 'flat field']

for buffer in buffers:

    # массив значений буффера
    buffer_values = []

    # массив значений интенсивонсти в УФ канале
    uv_from_statistical = []
    uv_err = []
    # массив значений интенсивонсти в синем канале
    blue_from_statistical = []
    blue_err = []
    # массив значений интенсивонсти ratio
    ratio_from_statistical = []
    ratio_err = []

    full_path = os.path.join(episode_directory, buffer)
    if os.path.isdir(full_path):
        os.chdir(full_path)

        # запишем имя буффера
        name_of_buffer = str(buffer)

        os.makedirs('processing', exist_ok=True)

        # список папок со значениями буффера
        buffer_value_dirs = os.listdir()
        buffer_value_dirs[:] = [d for d in buffer_value_dirs if d != 'processing']

        # сортировка

        folders = []

        for folder in buffer_value_dirs:
            # number = re.search(r'\d+.\d+', folder)
            number = float(folder)
            folders.append(number)

        folders.sort()

        # обработаем значения буффера
        for buffer_value in folders:
            value_int = float(buffer_value)
            buffer_values.append(value_int)
            stat_uv, sem_uv, stat_blue, sem_blue, stat_ratio, sem_ratio = (
                statistical_ratio(os.path.join(full_path, str(buffer_value)), average_count, 1)) \
                if name_of_protein == 'SypHer3s' and name_of_buffer == 'pH' and value_int <= 7.5 \
                else statistical_ratio(os.path.join(full_path, str(buffer_value)), average_count)
            uv_from_statistical.append(stat_uv)
            uv_err.append(sem_uv)
            blue_from_statistical.append(stat_blue)
            blue_err.append(sem_blue)
            ratio_from_statistical.append(stat_ratio)
            ratio_err.append(sem_ratio)
            print(buffer_value)

        data = {
            f'{name_of_buffer}': buffer_values,
            'uv': uv_from_statistical,
            'blue': blue_from_statistical,
            'ratio': ratio_from_statistical
        }

        df = pd.DataFrame(data)

        # Сохранение в Excel файл:
        df.to_excel(os.path.join(full_path, 'processing', 'buffer_uv_blue_ratio.xlsx'), index=False)

        graph_for_3(buffer_values, uv_from_statistical, uv_err, blue_from_statistical, blue_err,
                    ratio_from_statistical, ratio_err,
                    os.path.join(full_path, 'processing'), name_of_protein, name_of_buffer)
