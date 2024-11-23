import re
import shutil
import sys
import os

import numpy as np
from scipy.signal import medfilt
import cv2

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import inquirer

import win32file
import win32con
import pywintypes
import datetime

np.set_printoptions(threshold=sys.maxsize)


def get_creation_time_windows_local(filepath):
    """Получает время создания файла на Windows в локальном часовом поясе.

       Args:
        filepath: Путь к файлу.

       Returns:
        Время создания файла в локальном часовом поясе как объект datetime,
        или None, если произошла ошибка.
    """
    try:
        file_handle = win32file.CreateFile(
            filepath,
            win32con.GENERIC_READ,
            win32con.FILE_SHARE_READ,
            None,
            win32con.OPEN_EXISTING,
            win32con.FILE_ATTRIBUTE_NORMAL,
            None
        )

        creation_time_filetime = win32file.GetFileTime(file_handle)[0]  # Получаем FILETIME структуру
        win32file.CloseHandle(file_handle)

        # Преобразование FILETIME в datetime
        creation_time_seconds = creation_time_filetime.timestamp()  # timestamp() преобразует в секунды

        timestamp_utc = datetime.datetime.utcfromtimestamp(creation_time_seconds)

        # Преобразование из UTC в локальное время
        local_tz = datetime.datetime.now(datetime.timezone.utc).astimezone().tzinfo
        local_creation_time = timestamp_utc.replace(tzinfo=datetime.timezone.utc).astimezone(local_tz)

        return local_creation_time.strftime("%H:%M:%S:%f")

    except FileNotFoundError:
        print(f"Файл не найден: {filepath}")
        return None
    except pywintypes.error as e:
        print(f"Ошибка при получении времени создания: {e}")
        return None
    except Exception as e:  # Добавили общий обработчик исключений
        print(f"Произошла непредвиденная ошибка: {e}")
        return None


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
        frame_1_UV = False
    else:
        # frame_uv = frame_1
        # frame_blue = frame_2
        frame_1_UV = True
    return frame_1_UV


def soska_detection(image_for_detection):
    # выделение порога
    retval, image_with_porog = cv2.threshold(image_for_detection, 254, 255, 3)
    # viewImage(image_with_porog, 'thresh')

    # параметры точности поиска кругов
    a = 100
    b = 100
    # максимально и минимально возможные радиусы искомого круга
    max_radius = 300
    min_radius = 200

    circles = cv2.HoughCircles(cv2.medianBlur(image_with_porog, 5), cv2.HOUGH_GRADIENT, 0.001, 100,
                               param1=a, param2=b, minRadius=min_radius, maxRadius=max_radius)
    # подбираем максимально возможные параметры точности
    while circles is None:
        circles = cv2.HoughCircles(cv2.medianBlur(image_with_porog, 5), cv2.HOUGH_GRADIENT, 0.001, 100,
                                   param1=a, param2=b, minRadius=min_radius, maxRadius=max_radius)
        a -= 1
        b -= 1
    # если нашли круги, то нам нужен только с максимальным радиусом
    if circles is not None:
        circles = np.uint16(np.around(circles))
        # Находим круг с максимальным радиусом
        largest_circle = max(circles[0, :], key=lambda x: x[2])
        # записываем его координаты и радиус
        center_of_largest_circle = (largest_circle[0], largest_circle[1])
        radius_of_largest_circle = largest_circle[2]
        # рисование круга на картинке
        # cv2.circle(image_for_detection, center_of_largest_circle, radius_of_largest_circle, (0, 0, 255), 3)
        # viewImage(image_for_detection, 'with circle')
        return center_of_largest_circle, radius_of_largest_circle
    else:
        print('Круг найти не удалось')


# функция для записи в txt-файл
def write_to_txt(string: str, file_directory: str = os.getcwd(), name: str = 'noname'):
    with open(fr'{file_directory}\{name}.txt', 'w', encoding="UTF-8") as file_txt:
        file_txt.write(f'{string}\n')


# функция для построения и сохранения графика
def graph_for_3(x1: list, y1: list, x2: list, y2: list, x3: list, y3: list,
                name_of_graph: str = 'noname_graph', window_size=5):

    # сглаживание
    y1_smoothed = medfilt(y1, kernel_size=window_size)  # применение медианного фильтра
    y2_smoothed = medfilt(y2, kernel_size=window_size)
    y3_smoothed = medfilt(y3, kernel_size=window_size)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(x1, y1_smoothed, label='$F_{405}$', color='violet')
    ax1.plot(x2, y2_smoothed, label='$F_{473}$', color='blue')
    ax1.set_ylabel('Fluorescence signal')
    ax1.set_xlabel('Time, s')
    ax1.xaxis.set_major_locator(MaxNLocator(5))
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(x3, y3_smoothed, label='Ratio $F_{473}/F_{405}$', color='green')
    ax2.set_ylabel('Ratio signal')

    fig.suptitle('SypHer7')  # Заголовок для всей фигуры
    fig.legend(fontsize=14, loc="upper right", bbox_to_anchor=(1, 1))  # легенда для всей фигуры

    # Настройка общего вида
    plt.tight_layout()
    plt.savefig(name_of_graph)
    plt.show()


# определение контуров(в этом случае, кругов)
# def detection_contours(image_for_contours):
#     im_crop = image_for_contours
#     # выставляем порог по интенсивности
#     retval, im_porog = cv2.threshold(im_crop, 250, 255, 1)
#     viewImage(im_porog, 'gray with porog')
#     # Поиск контуров на изображении
#     contours, hierarchy = cv2.findContours(im_porog, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
#     for contour in contours:
#         shape = cv2.approxPolyDP(contour, 0.0001 * cv2.arcLength(contour, True), True)
#         x_cor = shape.ravel()[0]
#         y_cor = shape.ravel()[1] - 15
#
#         if len(shape) > 30:
#             cv2.drawContours(im_crop, [shape], -1, (0, 255, 0), 3)
#             cv2.putText(im_crop, "Prisoska", (x_cor, y_cor), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255))


# функция для расчёта усреднённого ratio-сигнала внутри присоски
def ratio_of_mean_channels(images_directory, averaging: int = 5, fps: int = 10):
    # переходим в мышиную папку
    os.chdir(images_directory)

    # получаем содержимое папки мыши
    files = os.listdir()

    # создадим директории обработки
    os.makedirs('Blue', exist_ok=True)  # exist_ok=True предотвращает ошибку, если папка уже существует
    blue_dir = fr'{images_directory}\Blue'
    os.makedirs('UV', exist_ok=True)
    uv_dir = fr'{images_directory}\UV'
    os.makedirs('Mean_Ratio', exist_ok=True)
    ratio_dir = fr'{images_directory}\Mean_Ratio'
    os.makedirs('Raw', exist_ok=True)
    raw_dir = fr'{images_directory}\Raw'
    os.makedirs('Graphs', exist_ok=True)
    graph_dir = fr'{images_directory}\Graphs'

    for file in files:
        image_path = os.path.join(images_directory, file)
        if not os.path.isdir(image_path):
            shutil.move(file, raw_dir)

    # перейдём в папку с кадрами
    os.chdir(raw_dir)

    # получаем список кадров, полученных от мыши
    images = os.listdir()

    # сортировка
    mouse_number = re.search(r'AM\d+-', images[0]).group()

    numbers = []

    for file in images:
        number = re.search(r'-\d+', file).group()
        number = int(number.replace('-', ''))
        numbers.append(number)

    numbers.sort()

    images = []

    for number in numbers:
        images.append(f'{mouse_number}{"{:03d}".format(number)}.tif')

    # найдём первый кадр в УФ (frame_1_UV_check проверяет, что первый кадр в массиве является УФ)
    image0 = cv2.imread(images[0], cv2.IMREAD_GRAYSCALE)
    image1 = cv2.imread(images[1], cv2.IMREAD_GRAYSCALE)
    frame_1_UV_check = UV_or_blue(image0, image1)
    frame_uv_1 = image0 if frame_1_UV_check else image1

    # сделаем срезы кадров УФ и синего
    if frame_1_UV_check:
        slice_UV = images[::2]
        slice_blue = images[1::2]
    else:
        slice_UV = images[1::2]
        slice_blue = images[::2]

    # получим центр и радиус отверстия присоски
    center, radius = soska_detection(frame_uv_1)  # первая итерация
    # n = 1.5   # множитель для радиуса
    # frame_UV = frame_UV[center[0] - int(n * radius):center[0] + int(n * radius),
    #                     center[1] - int(n * radius):center[1] + int(n * radius)]
    # viewImage(frame_UV, 'with circle')
    # center, radius = soska_detection(frame_UV)  # вторая итерация

    n = 0.5  # множитель радиуса

    # даннные для графиков

    # time = len(images)/10   # количество кадров делим на fps = секунды
    #
    # t1 = list(np.arange(0.1, time+0.2, 0.2))
    # t2 = list(np.arange(0.2, time+0.2, 0.2))

    intense_uv = []
    intense_blue = []
    intense_ratio = []
    timeline_uv = []
    t_uv = 1/fps if frame_1_UV_check else 2/fps
    timeline_blue = []
    t_blue = 2/fps if frame_1_UV_check else 1/fps
    timeline_ratio = []
    t_ratio = (1/fps) * 2 * averaging   # длительность кадра * 2 канала * количество кадров для усреднения
    # timeline_uv = [t1[i] if frame_1_UV_check else t2[i] for i in range(len(t1))]
    # timeline_blue = [t2[i] if frame_1_UV_check else t1[i] for i in range(len(t2))]
    # timeline_ratio = [i for i in range(1, int(time) + 1)]

    for i in range(0, int(len(images) / 2), averaging):
        images_uv = []
        images_blue = []

        if i + averaging > len(slice_UV):
            break
        # берём m-е усреднение
        for m in range(i, i + averaging):

            image_uv = cv2.imread(slice_UV[m], cv2.IMREAD_GRAYSCALE)

            image_blue = cv2.imread(slice_blue[m], cv2.IMREAD_GRAYSCALE)

            frame_m_UV_check = UV_or_blue(image_uv, image_blue)
            if not frame_m_UV_check == frame_1_UV_check:    # проверка, что порядок кадров не сбивается
                print(f'Я перепутал кадры на {slice_UV[m]}')
                exit(1)

            # UV
            shutil.copy(slice_UV[m], uv_dir)
            frame_uv_cropped = image_uv[center[0] - int(n * radius):center[0] + int(n * radius),
                                        center[1] - int(n * radius):center[1] + int(n * radius)]
            images_uv.append(frame_uv_cropped)
            intense_uv.append(np.sum(frame_uv_cropped))
            timeline_uv.append(t_uv)
            t_uv += 2/fps
            # creation_time_uv = f'УФ кадр {get_creation_time_windows_local(slice_UV[m])}'
            # # пишем таймстемп УФ кадра
            # write_to_txt(creation_time_uv, images_directory, 'UV_timestamps')
            #   Blue

            # Blue
            shutil.copy(slice_blue[m], blue_dir)
            frame_blue_cropped = image_blue[center[0] - int(n * radius):center[0] + int(n * radius),
                                            center[1] - int(n * radius):center[1] + int(n * radius)]
            images_blue.append(frame_blue_cropped)
            intense_blue.append(np.sum(frame_blue_cropped))
            timeline_blue.append(t_blue)
            t_blue += 2/fps
            # creation_time_blue = f'Синий кадр {get_creation_time_windows_local(slice_blue[m])}'
            # # пишем таймстемп синего кадра
            # write_to_txt(creation_time_blue, images_directory, 'Blue_timestamps')

            # # запишем оба таймстемпа в общий файл
            # write_to_txt(creation_time_uv if frame_1_UV_check else creation_time_blue,
            #              images_directory, 'All_timestamps')
            # write_to_txt(creation_time_blue if frame_1_UV_check else creation_time_uv,
            #              images_directory, 'All_timestamps')

        mean_uv = np.mean(images_uv, axis=0).astype(np.float32)
        mean_blue = np.mean(images_blue, axis=0).astype(np.float32)

        frame_ratio = np.clip(mean_blue / mean_uv, 0, 255).astype(np.float32)
        intense_ratio.append(frame_ratio.mean(axis=0).mean())
        timeline_ratio.append(t_ratio)
        t_ratio += (1/fps) * 2 * averaging

        os.chdir(ratio_dir)
        try:
            cv2.imwrite(f'{i + 5}.tif', frame_ratio)
        except:
            print('Проблемы с записью:')
            raise
        os.chdir(raw_dir)

    graph_for_3(timeline_uv, intense_uv, timeline_blue, intense_blue, timeline_ratio,
                intense_ratio, fr'{graph_dir}\{mouse_number}.png')


# определяем, где находится эпизод
episode_directory = os.getcwd()

# получаем список файлов в эпизоде
mouses = os.listdir()

mouse_directories = []

# создаём список мышиных папок
for mouse in mouses:
    full_path = os.path.join(episode_directory, mouse)
    if os.path.isdir(full_path):
        mouse_directories.append(mouse)

# определяем, по какому количеству кадров будем усреднять
average_count = 10

# спросим пользователя, хочет он запарсить конкретную папку или все
question = [
    inquirer.List(
        'dir_count',
        message="Сколько папок обрабатываем?",
        choices=['All', 'Select folder'],
    )
]

dir_count = inquirer.prompt(question)
match dir_count.get('dir_count'):
    case 'All':
        # парсим все изображения во всех папках
        for mouse_directory in mouse_directories:
            ratio_of_mean_channels(fr'{episode_directory}\{mouse_directory}', average_count)
            print(f'Обработал папку {mouse_directory}')
        print(f'\nОбработка всех папок завершена')
    case 'Select folder':
        question = [
            inquirer.List(
                'dir',
                message="Какую папку хотим обработать?",
                choices=mouse_directories,
            )
        ]
        mouse_directory = inquirer.prompt(question).get('dir')
        ratio_of_mean_channels(fr'{episode_directory}\{mouse_directory}', average_count)
        print(f'Обработал папку {mouse_directory}')
