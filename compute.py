import io
import numpy as np
import matplotlib
import os
import concurrent.futures
from datetime import datetime

# Установка бэкенда до импорта pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif"
})

os.environ["QT_QPA_PLATFORM"] = "windows"

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QImage

# Импорты diffractio
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.scalar_masks_XY import Scalar_mask_XY


def _worker_render_plane(u_after_lens_data, z_eval, p_label, num_pixels, wave_nm, cmap, params_for_overlay):
    """
    Статическая функция-воркер для выполнения расчета в отдельном процессе.
    u_after_lens_data - это кортеж (x, y, wave, u_matrix)
    """
    import matplotlib.pyplot as plt
    matplotlib.use('Agg')

    # Восстанавливаем поле из переданных данных
    x, y, wave_um, u_matrix = u_after_lens_data
    from diffractio.scalar_fields_XY import Scalar_field_XY
    u_field = Scalar_field_XY(x, y, wave_um)
    u_field.u = u_matrix

    # Распространение
    u_final = u_field.RS(z=z_eval)

    # Рендеринг в байты PNG
    fig = plt.figure(frameon=False)
    fig.set_size_inches(num_pixels / 100, num_pixels / 100)
    ax = plt.Axes(fig, (0., 0., 1., 1.))
    ax.set_axis_off()
    fig.add_axes(ax)

    intensity = np.abs(u_final.u) ** 2
    ax.imshow(intensity, aspect='auto', cmap=cmap)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, pad_inches=0)
    plt.close(fig)

    return buf.getvalue(), p_label, z_eval


class ImageGeneratorEngine(QObject):
    finished = pyqtSignal(list)

    def generate(self, params):
        plt.ioff()
        try:
            # Подготовка директории для сохранения
            save_dir = os.path.join(os.getcwd(), "output_images")
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # --- 1. ПАРАМЕТРЫ ---
            wave_nm = max(300.0, params.get('wavelength', 632.8))
            wave_um = wave_nm / 1000.0
            focal_mm = max(0.1, params.get('focal', 10.0))
            focal_um = focal_mm * 1000.0
            sim_w_mm = max(0.1, params.get('sim_width', 1.0))
            sim_w_um = sim_w_mm * 1000.0
            input_res = int(params.get('resolution', 1024))
            num_pixels = max(32, min(8192, input_res))
            lens_size_mm = float(params.get('lens_size', "0.75"))
            lens_radius_um = (lens_size_mm * 1000.0) / 2
            src_dist_um = float(params.get('source_distance', 0.0)) * 1000.0
            planes = params.get('planes', [1.0])
            cmap = self._get_cmap_for_wave(wave_nm)
            mode = params.get('mode', 'Lens')

            # --- 2. СЕТКА И ИСТОЧНИК ---
            limit = sim_w_um / 2
            x = np.linspace(-limit, limit, num_pixels)
            y = np.linspace(-limit, limit, num_pixels)

            u0 = Scalar_source_XY(x, y, wave_um)
            src_type = params.get('source_type', "Plane wave")

            if src_type == "Spherical wave":
                u0.spherical_wave(r0=(0, 0), z0=-(focal_um + src_dist_um))
            elif src_type == "Gauss beam":
                u0.gauss_beam(r0=(0, 0), w0=(lens_radius_um / 2, lens_radius_um / 2), z0=0)
            else:
                u0.plane_wave()

            if params.get('use_source_mask', False):
                src_mask = Scalar_mask_XY(x, y, wave_um)
                m_size = float(params.get('source_mask_size', "5.0")) * 1000.0
                if params.get('source_mask_type') == "Circle":
                    src_mask.circle(r0=(0, 0), radius=m_size / 2)
                else:
                    src_mask.square(r0=(0, 0), size=(m_size, m_size))
                u0 = u0 * src_mask

            # Подготовка результатов
            results_map = {}

            # --- 3. ПРЕДВАРИТЕЛЬНЫЙ РАСЧЕТ ДО ЛИНЗЫ ---
            if 'source' in planes:
                img = self._render_to_qimage(u0, num_pixels, cmap)
                self._add_overlay(img, "Плоскость: Источник", params)
                img.save(os.path.join(save_dir, f"{timestamp}_{mode}_source.png"))
                results_map['source'] = img

            u_at_lens = u0.RS(z=src_dist_um) if src_dist_um > 0 else u0

            # --- 4. ЭЛЕМЕНТ ---
            t0 = Scalar_mask_XY(x, y, wave_um)
            if mode == "Fresnel Zone Plate":
                t0.fresnel_lens(r0=(0, 0), radius=lens_radius_um, focal=focal_um, kind='amplitude', phase=np.pi)
                t0.inverse_amplitude()
            elif mode == "Fresnel Lens":
                t0.fresnel_lens(r0=(0, 0), radius=lens_radius_um, focal=focal_um, kind='phase')
            elif mode == "Photon Sieve":
                self._generate_custom_photon_sieve(
                    t0, lens_radius_um, focal_um, wave_um, num_pixels, limit, params
                )
            elif mode == "Circle":
                t0.circle(r0=(0, 0), radius=lens_radius_um)
            elif mode == "Square":
                t0.square(r0=(0, 0), size=(lens_radius_um * 2, lens_radius_um * 2))
            else:
                t0.lens(r0=(0, 0), radius=lens_radius_um, focal=focal_um)

            u_after_lens = u_at_lens * t0

            if 'lens' in planes:
                img = self._render_to_qimage(u_after_lens, num_pixels, cmap)
                self._add_overlay(img, f"Плоскость: Элемент ({mode})", params)
                img.save(os.path.join(save_dir, f"{timestamp}_{mode}_mask.png"))
                results_map['lens'] = img

            # --- 5. ПАРАЛЛЕЛЬНЫЙ РАСЧЕТ ПЛОСКОСТЕЙ Z ---
            numeric_planes = [p for p in planes if isinstance(p, (int, float))]

            if numeric_planes:
                u_data = (u_after_lens.x, u_after_lens.y, u_after_lens.wavelength, u_after_lens.u)

                with concurrent.futures.ProcessPoolExecutor() as executor:
                    futures = []
                    for p in numeric_planes:
                        # ЛОГИКА ОПРЕДЕЛЕНИЯ РАССТОЯНИЯ:
                        # Если p — это стандартный множитель, считаем относительно фокуса.
                        # Если нет (кастомное поле) — считаем как мм.
                        if p in [0.5, 1.0, 2.0]:
                            z_val = focal_um * p
                            label_text = f"Z: {p}x Focal ({z_val / 1000:.2f}мм)"
                        else:
                            z_val = p * 1000.0  # Перевод мм -> мкм
                            label_text = f"Z: Custom ({p:.2f}мм)"

                        futures.append(executor.submit(
                            _worker_render_plane,
                            u_data, z_val, p, num_pixels, wave_nm, cmap, params
                        ))

                    for future in concurrent.futures.as_completed(futures):
                        png_data, p_key, z_val = future.result()
                        img = QImage()
                        img.loadFromData(png_data)

                        # Формируем правильную подпись для оверлея
                        if p_key in [0.5, 1.0, 2.0]:
                            display_text = f"Z: {p_key}x Focal ({z_val / 1000:.2f}мм)"
                        else:
                            display_text = f"Z: Custom ({p_key:.2f}мм)"

                        self._add_overlay(img, display_text, params)

                        # Сохранение на диск
                        filename = f"{timestamp}_{mode}_z_{p_key}mm.png"
                        img.save(os.path.join(save_dir, filename))
                        results_map[p_key] = img

            # Сортировка и выдача
            final_list = []
            for key in ['source', 'lens']:
                if key in results_map: final_list.append(results_map[key])
            for k in sorted([k for k in results_map.keys() if isinstance(k, (int, float))]):
                final_list.append(results_map[k])

            self.finished.emit(final_list)

        except Exception as e:
            print(f"Ошибка в движке: {e}")
            self.finished.emit([])

    def _get_cmap_for_wave(self, wave):
        if wave < 450: return 'Purples'
        if wave < 500: return 'Blues'
        if wave < 570: return 'Greens'
        if wave < 590: return 'Wistia'
        return 'gist_heat'

    def _render_to_qimage(self, field, num_pixels, cmap):
        fig = plt.figure(frameon=False)
        fig.set_size_inches(num_pixels / 100, num_pixels / 100)
        ax = plt.Axes(fig, (0., 0., 1., 1.))
        ax.set_axis_off()
        fig.add_axes(ax)
        ax.imshow(np.abs(field.u) ** 2, aspect='auto', cmap=cmap)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100)
        plt.close(fig)
        buf.seek(0)
        img = QImage()
        img.loadFromData(buf.read())
        return img

    def _add_overlay(self, qimage, text, params):
        painter = QPainter(qimage)
        painter.setPen(QColor(255, 255, 255, 180))
        painter.drawText(20, 40, text)
        painter.drawText(20, 60, f"Res: {params.get('resolution')}px")
        painter.end()

    def _generate_custom_photon_sieve(self, field, radius_um, focal_um, wave_um, num_pixels, limit_um, params):
        """
        Генерация фотонного сита с исправленным центром и быстрым убавлением плотности к краям.
        """
        count_factor = float(params.get('sieve_holes_count_factor', 1.0))
        angular_dist = params.get('sieve_angular_dist', 'uniform')
        density_profile = params.get('sieve_density_profile', 'flat')
        taper_exponent = float(params.get('sieve_taper_speed', 4.0))

        field.u = np.zeros_like(field.u, dtype=complex)

        dx = field.x[1] - field.x[0]
        dy = field.y[1] - field.y[0]
        nyquist_limit = 2.5 * dx

        n = 1
        while True:
            r_n = np.sqrt(n * wave_um * focal_um + (n * wave_um / 2) ** 2)
            r_prev = np.sqrt((n - 1) * wave_um * focal_um + ((n - 1) * wave_um / 2) ** 2) if n > 1 else 0.0

            if r_n > radius_um:
                break

            w_n = r_n - r_prev
            d_n = 1.53 * w_n
            r_hole = d_n / 2.0

            if d_n < nyquist_limit:
                break

            if n == 1:
                angles = [0]
                r_pos = 0
            else:
                r_pos = r_n
                circumference = 2 * np.pi * r_n
                base_holes = int(circumference / (2.0 * d_n))

                density_multiplier = 1.0
                if density_profile == 'edge_taper':
                    density_multiplier = 1.0 - (r_n / radius_um) ** taper_exponent
                    density_multiplier = max(0.0, density_multiplier)

                num_holes = int(base_holes * count_factor * density_multiplier)

                if num_holes < 1:
                    n += 2
                    continue

                if angular_dist == 'random':
                    angles = np.linspace(0, 2 * np.pi, num_holes, endpoint=False)
                    jitter = (np.random.rand(num_holes) - 0.5) * (2 * np.pi / num_holes) * 0.8
                    angles += jitter
                else:
                    offset = np.random.rand() * 2 * np.pi
                    angles = np.linspace(0, 2 * np.pi, num_holes, endpoint=False) + offset

            for angle in angles:
                x_c = r_pos * np.cos(angle)
                y_c = r_pos * np.sin(angle)

                ix_min = max(0, int((x_c - r_hole - field.x[0]) / dx))
                ix_max = min(num_pixels, int((x_c + r_hole - field.x[0]) / dx) + 1)
                iy_min = max(0, int((y_c - r_hole - field.y[0]) / dy))
                iy_max = min(num_pixels, int((y_c + r_hole - field.y[0]) / dy) + 1)

                if ix_min >= ix_max or iy_min >= iy_max:
                    continue

                x_slice = field.x[ix_min:ix_max]
                y_slice = field.y[iy_min:iy_max]

                X_loc, Y_loc = np.meshgrid(x_slice, y_slice)
                dist_sq = (X_loc - x_c) ** 2 + (Y_loc - y_c) ** 2
                mask_loc = dist_sq <= r_hole ** 2
                field.u[iy_min:iy_max, ix_min:ix_max][mask_loc] = 1.0

            n += 2