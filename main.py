import cv2
import os
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QVBoxLayout,
                             QWidget, QPushButton, QFileDialog, QSlider, QHBoxLayout,
                             QMessageBox, QComboBox)
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen
from PyQt5.QtCore import Qt, QTimer, QPoint
import sys
import dlib
from scipy.spatial import Delaunay
import imageio
from datetime import datetime


class FaceAnimator:
    def __init__(self, image_path=None):
        self.image = None
        self.gray_image = None
        self.original_image = None

        # Инициализация детекторов
        self.face_detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

        self.eye_points = {'left': [], 'right': []}
        self.mouth_points = []
        self.all_points = []
        self.triangles = []

        if image_path:
            self.load_image(image_path)

    def load_image(self, image_path):
        """Загрузка изображения с обработкой ошибок."""
        try:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError("Не удалось прочитать файл изображения")

            self.image = img.copy()
            self.original_image = img.copy()
            self.gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        except Exception as e:
            raise ValueError(f"Ошибка загрузки изображения: {str(e)}")

    def detect_features(self):
        """Определяет черты лица и создает треугольники для деформации."""
        if self.gray_image is None:
            return False

        # Детектируем лица
        faces = self.face_detector(self.gray_image)
        if len(faces) == 0:
            return False

        # Берем первое лицо
        face = faces[0]

        # Получаем 68 landmarks лица
        shape = self.predictor(self.gray_image, face)
        self.all_points = [(float(shape.part(i).x), float(shape.part(i).y)) for i in range(68)]

        # Левый глаз (landmarks 36-41)
        self.eye_points['left'] = self.all_points[36:42]

        # Правый глаз (landmarks 42-47)
        self.eye_points['right'] = self.all_points[42:48]

        # Рот (landmarks 48-67)
        self.mouth_points = self.all_points[48:68]

        # Добавляем углы изображения для полного покрытия
        h, w = self.gray_image.shape
        self.all_points.extend([(0.0, 0.0), (float(w - 1), 0.0), (float(w - 1), float(h - 1)), (0.0, float(h - 1))])

        # Создаем триангуляцию Делоне
        points = np.array(self.all_points)
        tri = Delaunay(points)
        self.triangles = tri.simplices

        return True

    def animate_features(self, frame_id):
        """Анимирует черты лица и возвращает деформированное изображение."""
        if self.image is None:
            return self.image.copy(), {}

        # Создаем копию всех точек для анимации
        animated_points = np.array(self.all_points, dtype=np.float32).copy()

        # Параметры анимации
        mouth_speed = 0.25
        eye_blink_speed = 0.15
        mouth_amplitude = 5
        eye_amplitude = 3

        # Анимация рта (landmarks 48-67)
        if len(self.mouth_points) > 0:
            center_mouth = np.mean(self.mouth_points, axis=0)
            for i in range(48, 68):
                if i < len(animated_points):
                    x, y = animated_points[i]
                    dx = center_mouth[0] - animated_points[48][0]
                    if dx != 0:
                        dy = mouth_amplitude * np.sin(frame_id * mouth_speed) * (1 - abs(x - center_mouth[0]) / dx)
                        animated_points[i][1] = y + dy

        # Анимация глаз (мигание)
        for eye, points_range in [('left', range(36, 42)), ('right', range(42, 48))]:
            if points_range.start < len(animated_points) and points_range.stop <= len(animated_points):
                center_eye = np.mean(animated_points[points_range], axis=0)

                if np.sin(frame_id * eye_blink_speed) > 0.7:
                    offset = eye_amplitude * np.sin(frame_id * eye_blink_speed * 3)
                    for i in points_range:
                        if i < len(animated_points):
                            x, y = animated_points[i]
                            dx = center_eye[0] - animated_points[points_range.start][0]
                            if dx != 0:
                                dy = offset * (1 - abs(x - center_eye[0]) / dx)
                                animated_points[i][1] = y + dy

        # Применяем деформацию изображения
        warped_image = self.warp_image(animated_points)

        # Подготовка точек для отображения
        display_points = {
            'mouth': [tuple(map(int, p)) for p in animated_points[48:68] if len(animated_points) > 48],
            'left': [tuple(map(int, p)) for p in animated_points[36:42] if len(animated_points) > 36],
            'right': [tuple(map(int, p)) for p in animated_points[42:48] if len(animated_points) > 42]
        }

        return warped_image, display_points

    def warp_image(self, new_points):
        """Деформирует изображение на основе новых позиций точек."""
        if len(self.triangles) == 0 or self.image is None:
            return self.image.copy()

        h, w = self.image.shape[:2]
        warped = np.zeros_like(self.image)

        # Преобразуем исходные точки
        old_points = np.array(self.all_points, dtype=np.float32)
        new_points = np.array(new_points, dtype=np.float32)

        for tri in self.triangles:
            try:
                # Получаем точки треугольника
                src_tri = old_points[tri]
                dst_tri = new_points[tri]

                # Находим ограничивающие прямоугольники
                r1 = cv2.boundingRect(src_tri.reshape(-1, 2))
                r2 = cv2.boundingRect(dst_tri.reshape(-1, 2))

                # Смещаем точки относительно прямоугольников
                src_tri_shifted = src_tri - np.array([r1[0], r1[1]])
                dst_tri_shifted = dst_tri - np.array([r2[0], r2[1]])

                # Вычисляем матрицу преобразования
                warp_mat = cv2.getAffineTransform(
                    src_tri_shifted.astype(np.float32),
                    dst_tri_shifted.astype(np.float32))

                # Применяем преобразование
                patch = self.image[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
                patch_warped = cv2.warpAffine(
                    patch, warp_mat, (r2[2], r2[3]),
                    None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

                # Создаем маску
                mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
                cv2.fillConvexPoly(mask, np.int32(dst_tri_shifted), (1, 1, 1), 16, 0)

                # Накладываем результат
                warped[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]] = \
                    warped[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]] * (1 - mask) + patch_warped * mask

            except Exception as e:
                print(f"Ошибка деформации треугольника: {str(e)}")
                continue

        return warped

    def save_animation(self, frames, output_path, fps=30, format='mp4'):
        """
        Сохраняет анимацию в указанном формате
        :param frames: список кадров анимации
        :param output_path: путь для сохранения
        :param fps: кадровая частота
        :param format: формат ('mp4', 'gif', 'png_sequence')
        """
        if not frames:
            raise ValueError("Нет кадров для сохранения")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if format == 'mp4':
            output_path = f"{output_path}_{timestamp}.mp4"
            height, width = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            for frame in frames:
                out.write(frame)
            out.release()

        elif format == 'gif':
            output_path = f"{output_path}_{timestamp}.gif"
            # Конвертируем BGR в RGB для GIF
            rgb_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
            imageio.mimsave(output_path, rgb_frames, fps=fps)

        elif format == 'png_sequence':
            os.makedirs(output_path, exist_ok=True)
            for i, frame in enumerate(frames):
                cv2.imwrite(f"{output_path}/frame_{i:04d}.png", frame)

        return output_path


class AnimationEditor(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Face Animation Tool")
        self.setGeometry(100, 100, 800, 600)

        # Инициализация UI элементов
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)

        self.load_button = QPushButton("Load Image", self)
        self.animate_button = QPushButton("Play Animation", self)
        self.toggle_points_button = QPushButton("Hide Points", self)
        self.save_button = QPushButton("Save Animation", self)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)

        # Выбор формата сохранения
        self.format_combo = QComboBox(self)
        self.format_combo.addItems(["MP4", "GIF", "PNG Sequence"])

        # Настройка layout
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout()
        button_layout = QHBoxLayout()
        save_layout = QHBoxLayout()

        button_layout.addWidget(self.load_button)
        button_layout.addWidget(self.animate_button)
        button_layout.addWidget(self.toggle_points_button)

        save_layout.addWidget(self.save_button)
        save_layout.addWidget(self.format_combo)

        layout.addLayout(button_layout)
        layout.addWidget(self.image_label)
        layout.addWidget(self.slider)
        layout.addLayout(save_layout)

        central_widget.setLayout(layout)

        # Инициализация аниматора
        self.face_animator = None
        self.frame_id = 0
        self.is_playing = False
        self.show_points = True
        self.animation_frames = []

        # Настройка таймера
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_animation)

        # Подключение сигналов
        self.load_button.clicked.connect(self.load_image)
        self.animate_button.clicked.connect(self.toggle_animation)
        self.toggle_points_button.clicked.connect(self.toggle_points)
        self.slider.valueChanged.connect(self.update_slider)
        self.save_button.clicked.connect(self.save_animation)

    def load_image(self):
        """Загружает изображение и инициализирует аниматор."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Image Files (*.png *.jpg *.jpeg *.bmp)")

        if file_path:
            try:
                self.face_animator = FaceAnimator(file_path)
                if not self.face_animator.detect_features():
                    QMessageBox.warning(self, "Warning", "No faces detected in the image!")
                    return

                self.frame_id = 0
                self.animation_frames = []
                self.update_display()

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load image: {str(e)}")

    def toggle_animation(self):
        """Включает/выключает анимацию."""
        if self.face_animator is None:
            QMessageBox.warning(self, "Warning", "Please load an image first!")
            return

        self.is_playing = not self.is_playing

        if self.is_playing:
            self.animate_button.setText("Stop Animation")
            self.timer.start(30)  # 30ms ~ 33 FPS
        else:
            self.animate_button.setText("Play Animation")
            self.timer.stop()

    def toggle_points(self):
        """Переключает отображение точек."""
        self.show_points = not self.show_points
        self.toggle_points_button.setText("Hide Points" if self.show_points else "Show Points")
        self.update_display()

    def update_slider(self, value):
        """Обновляет кадр анимации по слайдеру."""
        if not self.is_playing and self.face_animator is not None:
            self.frame_id = value
            self.update_display()

    def update_animation(self):
        """Обновляет анимацию для следующего кадра."""
        self.frame_id += 1
        self.slider.setValue(self.frame_id % 100)
        self.update_display()

    def update_display(self):
        """Обновляет отображение изображения."""
        if self.face_animator is None:
            return

        try:
            # Получаем текущий кадр анимации
            warped_image, points = self.face_animator.animate_features(self.frame_id)

            if warped_image is None:
                return

            # Сохраняем кадр для анимации
            if self.is_playing:
                self.animation_frames.append(warped_image.copy())
                # Ограничиваем размер буфера
                if len(self.animation_frames) > 1000:
                    self.animation_frames = self.animation_frames[-1000:]

            # Конвертируем в QImage
            height, width, channel = warped_image.shape
            bytes_per_line = 3 * width
            q_img = QImage(warped_image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()

            # Отображаем точки, если нужно
            if self.show_points:
                painter = QPainter(q_img)
                painter.setPen(QPen(Qt.red, 2))

                # Рисуем точки рта
                for point in points.get('mouth', []):
                    painter.drawEllipse(QPoint(*point), 3, 3)

                # Рисуем точки глаз
                for eye in ['left', 'right']:
                    for point in points.get(eye, []):
                        painter.drawEllipse(QPoint(*point), 3, 3)

                painter.end()

            # Устанавливаем изображение в QLabel
            pixmap = QPixmap.fromImage(q_img)
            self.image_label.setPixmap(pixmap.scaled(
                self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        except Exception as e:
            print(f"Ошибка при обновлении отображения: {str(e)}")

    def save_animation(self):
        """Обработчик кнопки сохранения"""
        if not self.animation_frames:
            QMessageBox.warning(self, "Warning", "No animation frames to save!")
            return

        # Получаем выбранный формат
        format_map = {
            "MP4": "mp4",
            "GIF": "gif",
            "PNG Sequence": "png_sequence"
        }
        selected_format = format_map[self.format_combo.currentText()]

        # Диалог выбора места сохранения
        options = QFileDialog.Options()
        default_name = "animation"

        if selected_format in ("mp4", "gif"):
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Animation", default_name,
                f"{selected_format.upper()} Files (*.{selected_format})",
                options=options)
        else:
            path = QFileDialog.getExistingDirectory(
                self, "Select Directory for PNG Sequence")

        if path:
            try:
                saved_path = self.face_animator.save_animation(
                    self.animation_frames,
                    path,
                    fps=30,
                    format=selected_format)

                QMessageBox.information(
                    self, "Success",
                    f"Animation saved successfully to:\n{saved_path}")

            except Exception as e:
                QMessageBox.critical(
                    self, "Error",
                    f"Failed to save animation:\n{str(e)}")

    def resizeEvent(self, event):
        """Обрабатывает изменение размера окна."""
        super().resizeEvent(event)
        self.update_display()


if __name__ == "__main__":
    # Проверяем наличие модели dlib
    if not os.path.exists("shape_predictor_68_face_landmarks.dat"):
        QMessageBox.critical(None, "Error",
                             "Model file 'shape_predictor_68_face_landmarks.dat' not found.\n"
                             "Download it from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2\n"
                             "Unzip and place in the same directory as this script.")
        sys.exit(1)

    app = QApplication(sys.argv)
    window = AnimationEditor()
    window.show()
    sys.exit(app.exec_())