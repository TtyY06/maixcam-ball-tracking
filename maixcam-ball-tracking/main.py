"""
MaixCAM-Pro 高帧率钢球识别程序 V2
目标：识别循环接近摄像头上限 30 FPS

核心优化：
1. 摄像头直接输出中心裁剪后的 320×90 灰度图，减少采集、识别、显示和JPEG编码数据量；
2. 只处理水管内部窄 ROI；
3. 用“一维局部对比度投影”代替 CLAHE、Canny、轮廓、形态学和霍夫圆；
4. 只沿钢球运动方向搜索，检测量从二维目标检测降为一维峰值检测；
5. 使用 Alpha-Beta 跟踪，只保留必要的时序约束；
6. 检测每帧运行，显示每 3 帧更新一次，控制数据仍保持约 30 Hz；
7. 内置耗时统计，终端显示 read/detect/display 各阶段耗时。

本版本保持钢球识别算法、摄像头和UART帧长度不变。
在原中心、-5 cm、+5 cm三个可调十字基础上，新增可调“稳定位置”十字；
UART原目标中心Y字段改为稳定位置十字的X像素坐标。
识别仍使用320×90，仅在MJPEG发送前将带标记画面整体放大到640×180。
"""

from maix import camera, image, display, app, time, touchscreen, uart, http
import cv2
import numpy as np
import math


# ============================== 配置区 ==============================

# 识别分辨率。
# 320×90采用与原320×180相同宽度，只保留纵向中间一半。
# MaixPy在输出宽高比变化时会进行居中裁剪。
FRAME_W = 320
FRAME_H = 90
CAMERA_FPS = 60
CAMERA_BUFF_NUM = 4

# 水管 ROI，坐标基于新的320×90图像。
# 原320×180的中间裁剪范围为y=45~134；
# 原ROI y=52~107完整保留，因此新ROI_Y=52-45=7，ROI_H仍为56。
ROI_X = 10
ROI_Y = 7
ROI_W = 300
ROI_H = 56

# ROI 内真正参与检测的纵向带。
# 应只覆盖凹槽内部，尽量排除上下管壁边缘。
BAND_Y0 = 18
BAND_Y1 = 38

# 25 cm 摆杆的左右有效端点。X坐标与原320×180版本完全一致。
PIPE_LEFT_X = 15
PIPE_RIGHT_X = 305
PIPE_LENGTH_CM = 25.0

TARGET_X = int(round((PIPE_LEFT_X + PIPE_RIGHT_X) * 0.5))
PIPE_CENTER_Y = ROI_Y + (BAND_Y0 + BAND_Y1) // 2

# 320×90下钢球像素半径初值。横向缩放不变，因此半径参数不变。
BALL_RADIUS_MIN = 3.5
BALL_RADIUS_MAX = 10.0
BALL_RADIUS_EXPECT = 5.5

# 一维局部对比度参数。
# SMALL_BLUR 用来估计钢球周围局部背景；
# PROFILE_SMOOTH_X 接近钢球直径；
# BASELINE_SMOOTH_X 必须明显大于钢球直径，用于去除宽范围阴影。
SMALL_BLUR = 9
PROFILE_SMOOTH_X = 7
BASELINE_SMOOTH_X = 41

# 检测门限。
# 漏检：先降低 MIN_SNR，再降低 MIN_PEAK。
# 误检：先提高 MIN_SNR，再提高 MIN_UNIQUENESS。
MIN_PEAK = 2.4
MIN_SNR = 3.8
MIN_UNIQUENESS = 0.04

# 跟踪窗口，单位：像素。
TRACK_HALF_WIDTH = 45
MAX_PREDICT_FRAMES = 3
MAX_LOST_FRAMES = 10
FULL_SEARCH_INTERVAL = 8

# 坐标滤波。ALPHA 越大越跟手，越小越平滑。
TRACK_ALPHA = 0.78
TRACK_BETA = 0.10

# 显示设置：
# 检测每帧运行；显示每 DISPLAY_EVERY_N 帧更新一次。
# 设为 3 时，识别约 30 Hz、预览约 10 Hz。
# 调识别时推荐 3；需要观察连续画面可改为 2。
ENABLE_DISPLAY = True
DISPLAY_EVERY_N = 3

# ------------------------- 触摸调节中心点配置 -------------------------
# 触摸屏只负责修改目标中心 TARGET_X，不参与钢球检测。
ENABLE_TARGET_TOUCH = True

# 每次点击左右半屏，目标中心移动的像素数。
TARGET_MOVE_STEP = 1

# 长按时：先等待一段时间，再按固定周期连续移动。
TOUCH_HOLD_DELAY_MS = 350
TOUCH_REPEAT_INTERVAL_MS = 10

# 中心点按钮位于画面顶部；按钮只画在preview副本上，不影响识别输入。
TARGET_BUTTON_X = 250
TARGET_BUTTON_Y = 2
TARGET_BUTTON_W = 68
TARGET_BUTTON_H = 22

# ---------------------- ±5 cm 标定十字与按钮配置 ----------------------
CALIBRATION_MOVE_STEP = 1

# 底部三个按钮等宽排列，彼此留出14像素间隔，均不超出320×90画面。
MINUS5_BUTTON_X = 2
MINUS5_BUTTON_Y = 66
MINUS5_BUTTON_W = 96
MINUS5_BUTTON_H = 22

STABLE_BUTTON_X = 112
STABLE_BUTTON_Y = 66
STABLE_BUTTON_W = 96
STABLE_BUTTON_H = 22

PLUS5_BUTTON_X = 222
PLUS5_BUTTON_Y = 66
PLUS5_BUTTON_W = 96
PLUS5_BUTTON_H = 22

CALIBRATION_CROSS_SIZE = 10
STABLE_CROSS_SIZE = 14

MINUS5_CROSS_COLOR = (255, 255, 0)
STABLE_CROSS_COLOR = (255, 0, 255)
PLUS5_CROSS_COLOR = (0, 128, 255)
# --------------------------------------------------------------------

# ---------------------------- 串口发送配置 ----------------------------
# 是否启用 MaixCAM-Pro -> 单片机串口数据发送。
ENABLE_UART_SEND = True

# 参考 zhonxinweishibie.py，使用 MaixCAM-Pro 的 UART0。
# MaixCAM-Pro TX 接单片机 RX，双方 GND 必须共地。
UART_DEVICE = "/dev/ttyS0"
UART_BAUDRATE = 115200

# 串口发送周期，单位 ms。
# 30 ms 对应约 33 Hz；实际发送频率不会超过识别主循环帧率。
UART_SEND_INTERVAL_MS = 30

# 固定协议字节。
UART_FRAME_HEADER = 0xAA
UART_FRAME_TAIL = 0xBB
UART_PROTOCOL_VERSION = 0x01

# 丢失钢球时，球坐标发送 0xFFFF。
# 单片机收到该值后，不应把它当成正常像素坐标。
UART_INVALID_COORD = 0xFFFF

# 固定帧长度：18 字节。
UART_FRAME_LENGTH = 18
# --------------------------------------------------------------------

# ------------------------ HTTP MJPEG 浏览器图传配置 ------------------------
# 浏览器收到的每一张JPEG都由“当前灰度帧 + 当前帧识别结果”直接合成，
# 不再通过独立UDP坐标叠加，因此真实画面和虚拟标记不会发生跨通道错位。
# 摄像头、识别、跟踪、触摸和UART仍使用320×90坐标。
# 仅浏览器MJPEG在发送前整体放大到640×180。
MJPEG_W = FRAME_W * 2
MJPEG_H = FRAME_H * 2
MJPEG_PORT = 8000
MJPEG_CLIENT_NUMBER = 4

# 2倍整数放大采用最近邻插值，计算量较低，
# 并且不会把四个十字和钢球标记的边缘额外模糊。
MJPEG_RESIZE_INTERPOLATION = cv2.INTER_NEAREST

# MaixCAM的JPEG质量有效范围为51~100。
# 70在清晰度、带宽和编码耗时之间较均衡。
MJPEG_JPEG_QUALITY = 70

# 每2帧发送一次，摄像头30FPS时浏览器约15FPS。
# 识别仍然每帧执行，UART仍按30ms周期发送。
MJPEG_EVERY_N_FRAME = 3
# --------------------------------------------------------------------

# 显示一维响应曲线会增加少量开销，默认关闭。
SHOW_RESPONSE_GRAPH = False

# 终端输出周期。打印太频繁会降低 FPS。
PRINT_INTERVAL_MS = 1000

# 摄像头方向。
H_MIRROR = 0
V_FLIP = 0

# 手动曝光：快速滚动时建议在补光充足后使用 6000~10000 us。
# 设为 0 表示保持自动曝光。
MANUAL_EXPOSURE_US = 0
MANUAL_GAIN = 1800

# ==================================================================


PX_PER_CM = (PIPE_RIGHT_X - PIPE_LEFT_X) / PIPE_LENGTH_CM

# ±5 cm 十字初始位置；后续可分别独立手动标定。
MINUS5_X = int(round(TARGET_X - 5.0 * PX_PER_CM))
PLUS5_X = int(round(TARGET_X + 5.0 * PX_PER_CM))

# 新增稳定位置十字默认位于中心与+5 cm之间，避免上电时与现有十字重叠。
# 后续可通过触摸按钮独立移动到实际要求的钢球稳定位置。
STABLE_X = int(round(TARGET_X + 2.5 * PX_PER_CM))

MINUS5_X = max(PIPE_LEFT_X, min(PIPE_RIGHT_X, MINUS5_X))
STABLE_X = max(PIPE_LEFT_X, min(PIPE_RIGHT_X, STABLE_X))
PLUS5_X = max(PIPE_LEFT_X, min(PIPE_RIGHT_X, PLUS5_X))


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


class FastTracker:
    """仅跟踪钢球横坐标，避免不必要的二维状态计算。"""

    def __init__(self):
        self.valid = False
        self.measured = False

        self.x = 0.0
        self.vx = 0.0
        self.y = float(PIPE_CENTER_Y)
        self.radius = BALL_RADIUS_EXPECT
        self.confidence = 0.0

        self.lost_frames = 0
        self.last_ms = time.ticks_ms()

    def predict(self, now_ms=None):
        if not self.valid:
            return None

        if now_ms is None:
            now_ms = time.ticks_ms()

        dt = clamp((now_ms - self.last_ms) * 0.001, 0.005, 0.10)
        return self.x + self.vx * dt

    def update(self, measured_x, measured_y, measured_radius, confidence):
        now_ms = time.ticks_ms()
        dt = clamp((now_ms - self.last_ms) * 0.001, 0.005, 0.10)
        self.last_ms = now_ms

        if not self.valid:
            self.x = float(measured_x)
            self.vx = 0.0
            self.valid = True
        else:
            predicted_x = self.x + self.vx * dt
            residual = float(measured_x) - predicted_x

            self.x = predicted_x + TRACK_ALPHA * residual
            self.vx = self.vx + TRACK_BETA * residual / dt

        self.y = 0.75 * self.y + 0.25 * float(measured_y)
        self.radius = 0.82 * self.radius + 0.18 * float(measured_radius)
        self.confidence = 0.60 * self.confidence + 0.40 * float(confidence)

        self.lost_frames = 0
        self.measured = True

    def miss(self):
        self.measured = False

        if not self.valid:
            return

        now_ms = time.ticks_ms()
        dt = clamp((now_ms - self.last_ms) * 0.001, 0.005, 0.10)
        self.last_ms = now_ms

        self.x += self.vx * dt
        self.vx *= 0.90
        self.confidence *= 0.72
        self.lost_frames += 1

        if self.lost_frames > MAX_LOST_FRAMES:
            self.valid = False
            self.vx = 0.0
            self.confidence = 0.0

    def usable(self):
        return self.valid and self.lost_frames <= MAX_PREDICT_FRAMES


class FastBallDetector:
    """
    高速钢球检测器。

    钢球位于横向水管中，只沿 X 方向滚动，因此无需每帧执行完整二维圆检测。
    算法对 ROI 每一列计算局部明暗变化能量，钢球的高光、阴影和外轮廓都会形成
    明显的一维峰值，再结合峰值信噪比、唯一性和历史位置进行判定。
    """

    def __init__(self):
        self.tracker = FastTracker()
        self.frame_index = 0

        self.last_profile = np.zeros(ROI_W, dtype=np.float32)
        self.last_response = np.zeros(ROI_W, dtype=np.float32)

        self.last_peak = 0.0
        self.last_snr = 0.0
        self.last_uniqueness = 0.0
        self.last_search_lo = 0
        self.last_search_hi = ROI_W

    def _search_range(self):
        pipe_lo = max(0, PIPE_LEFT_X - ROI_X)
        pipe_hi = min(ROI_W, PIPE_RIGHT_X - ROI_X + 1)

        # 定期完整搜索，避免追踪器锁定错误目标后无法恢复。
        force_full = self.frame_index % FULL_SEARCH_INTERVAL == 0

        if self.tracker.valid and self.tracker.lost_frames <= 2 and not force_full:
            predicted_global_x = self.tracker.predict()

            if predicted_global_x is not None:
                predicted_local_x = int(round(predicted_global_x - ROI_X))

                lo = max(pipe_lo, predicted_local_x - TRACK_HALF_WIDTH)
                hi = min(pipe_hi, predicted_local_x + TRACK_HALF_WIDTH + 1)

                if hi - lo >= 30:
                    return lo, hi

        return pipe_lo, pipe_hi

    @staticmethod
    def _smooth_1d(values, width):
        if width <= 1:
            return values

        if width % 2 == 0:
            width += 1

        return cv2.blur(
            values.reshape(1, -1),
            (width, 1)
        ).reshape(-1)

    def _estimate_y(self, contrast_band, local_x):
        """
        只在峰值附近的小窗口估计 Y，避免对整个 ROI 做二维轮廓分析。
        """
        half_patch = int(max(4, round(BALL_RADIUS_EXPECT * 1.6)))

        x0 = max(0, local_x - half_patch)
        x1 = min(contrast_band.shape[1], local_x + half_patch + 1)

        patch = contrast_band[:, x0:x1]
        if patch.size == 0:
            return float(PIPE_CENTER_Y)

        row_energy = patch.mean(axis=1).astype(np.float32)
        baseline = float(np.median(row_energy))

        weights = row_energy - baseline
        weights[weights < 0.0] = 0.0

        weight_sum = float(weights.sum())
        if weight_sum < 1e-3:
            return float(PIPE_CENTER_Y)

        rows = np.arange(
            BAND_Y0,
            BAND_Y1,
            dtype=np.float32
        )

        local_y = float((rows * weights).sum() / weight_sum)
        return float(ROI_Y) + local_y

    def _estimate_radius(self, response, peak_x, baseline):
        """
        根据一维峰值半高宽估算半径；估算失败时回退到标定半径。
        """
        peak_value = float(response[peak_x])
        threshold = baseline + 0.45 * max(0.0, peak_value - baseline)

        left = peak_x
        right = peak_x

        max_half_width = int(math.ceil(BALL_RADIUS_MAX * 2.2))

        while (
            left > 0 and
            peak_x - left < max_half_width and
            response[left - 1] >= threshold
        ):
            left -= 1

        while (
            right + 1 < response.size and
            right - peak_x < max_half_width and
            response[right + 1] >= threshold
        ):
            right += 1

        width = right - left + 1
        radius = 0.55 * float(width)

        return float(clamp(
            radius,
            BALL_RADIUS_MIN,
            BALL_RADIUS_MAX
        ))

    def process(self, gray_frame):
        self.frame_index += 1

        roi = gray_frame[
            ROI_Y:ROI_Y + ROI_H,
            ROI_X:ROI_X + ROI_W
        ]

        band = roi[BAND_Y0:BAND_Y1, :]

        # 一次小尺度模糊得到局部背景。
        local_background = cv2.GaussianBlur(
            band,
            (SMALL_BLUR, SMALL_BLUR),
            0
        )

        # 绝对差分同时响应亮反光和暗阴影。
        contrast = cv2.absdiff(
            band,
            local_background
        )

        # 将二维检测压缩为沿 X 方向的一维能量曲线。
        profile = contrast.mean(axis=0).astype(np.float32)
        profile = self._smooth_1d(
            profile,
            PROFILE_SMOOTH_X
        )

        # 去除宽范围光照变化和管壁缓慢纹理。
        broad_baseline = self._smooth_1d(
            profile,
            BASELINE_SMOOTH_X
        )

        response = profile - broad_baseline
        response[response < 0.0] = 0.0

        search_lo, search_hi = self._search_range()
        search_response = response[search_lo:search_hi]

        self.last_profile = profile
        self.last_response = response
        self.last_search_lo = search_lo
        self.last_search_hi = search_hi

        if search_response.size < 3:
            self.tracker.miss()
            return self.tracker

        local_peak_index = int(np.argmax(search_response))
        peak_x = search_lo + local_peak_index
        peak_value = float(response[peak_x])

        response_median = float(np.median(search_response))
        noise_mad = float(
            np.median(np.abs(search_response - response_median))
        ) + 0.35

        prominence = peak_value - response_median
        snr = prominence / noise_mad

        # 计算第二高峰，排除钢球自身附近区域。
        exclusion = int(max(5, round(BALL_RADIUS_EXPECT * 2.2)))
        second_response = search_response.copy()

        ex0 = max(0, local_peak_index - exclusion)
        ex1 = min(
            second_response.size,
            local_peak_index + exclusion + 1
        )
        second_response[ex0:ex1] = 0.0

        second_peak = (
            float(np.max(second_response))
            if second_response.size > 0 else 0.0
        )

        uniqueness = (
            (peak_value - second_peak) /
            max(peak_value, 0.5)
        )
        uniqueness = float(clamp(uniqueness, 0.0, 1.0))

        detected = (
            peak_value >= MIN_PEAK and
            snr >= MIN_SNR and
            uniqueness >= MIN_UNIQUENESS
        )

        self.last_peak = peak_value
        self.last_snr = snr
        self.last_uniqueness = uniqueness

        if detected:
            # 峰值附近做加权重心，获得亚像素 X。
            center_half_width = int(
                max(4, round(BALL_RADIUS_EXPECT * 1.8))
            )

            x0 = max(0, peak_x - center_half_width)
            x1 = min(response.size, peak_x + center_half_width + 1)

            local_response = response[x0:x1].copy()
            local_response -= response_median
            local_response[local_response < 0.0] = 0.0

            weight_sum = float(local_response.sum())

            if weight_sum > 1e-3:
                x_coordinates = np.arange(
                    x0,
                    x1,
                    dtype=np.float32
                )
                subpixel_local_x = float(
                    (x_coordinates * local_response).sum() /
                    weight_sum
                )
            else:
                subpixel_local_x = float(peak_x)

            global_x = float(ROI_X) + subpixel_local_x
            global_y = self._estimate_y(contrast, peak_x)
            radius = self._estimate_radius(
                response,
                peak_x,
                response_median
            )

            # 综合信噪比、唯一性和绝对峰值形成置信度。
            snr_score = clamp((snr - MIN_SNR) / 5.0, 0.0, 1.0)
            peak_score = clamp(
                (peak_value - MIN_PEAK) / 8.0,
                0.0,
                1.0
            )

            confidence = clamp(
                0.45 * snr_score +
                0.30 * uniqueness +
                0.25 * peak_score,
                0.0,
                1.0
            )

            self.tracker.update(
                global_x,
                global_y,
                radius,
                confidence
            )
        else:
            self.tracker.miss()

        return self.tracker



class TargetTouchController:
    """
    触摸目标中心、稳定位置和 ±5 cm 标定点控制器。

    四个移动模式互斥：
    - TARGET：原目标中心；
    - MINUS5：-5 cm 标定十字；
    - STABLE：指定钢球稳定位置十字；
    - PLUS5：+5 cm 标定十字。

    点击对应按钮开启移动模式；点击屏幕左/右半边移动；
    长按可连续移动；再次点击当前按钮关闭。
    所有UI只画在preview副本上，不修改识别输入gray。
    """

    MODE_NONE = 0
    MODE_TARGET = 1
    MODE_MINUS5 = 2
    MODE_PLUS5 = 3
    MODE_STABLE = 4

    def __init__(self, disp):
        self.disp = disp
        self.ts = touchscreen.TouchScreen()
        self.active_mode = self.MODE_NONE
        self.previous_pressed = False
        self.press_started_ms = 0
        self.last_repeat_ms = 0
        self.press_on_button = False

    @property
    def move_mode(self):
        # 兼容原UART状态bit2：仍只表示中心点移动模式。
        return self.active_mode == self.MODE_TARGET

    @staticmethod
    def _inside_rect(x, y, rx, ry, rw, rh):
        return rx <= x < rx + rw and ry <= y < ry + rh

    @classmethod
    def _button_mode_at(cls, x, y):
        if cls._inside_rect(
            x, y,
            TARGET_BUTTON_X, TARGET_BUTTON_Y,
            TARGET_BUTTON_W, TARGET_BUTTON_H
        ):
            return cls.MODE_TARGET

        if cls._inside_rect(
            x, y,
            MINUS5_BUTTON_X, MINUS5_BUTTON_Y,
            MINUS5_BUTTON_W, MINUS5_BUTTON_H
        ):
            return cls.MODE_MINUS5

        if cls._inside_rect(
            x, y,
            STABLE_BUTTON_X, STABLE_BUTTON_Y,
            STABLE_BUTTON_W, STABLE_BUTTON_H
        ):
            return cls.MODE_STABLE

        if cls._inside_rect(
            x, y,
            PLUS5_BUTTON_X, PLUS5_BUTTON_Y,
            PLUS5_BUTTON_W, PLUS5_BUTTON_H
        ):
            return cls.MODE_PLUS5

        return cls.MODE_NONE

    def _toggle_mode(self, selected_mode):
        if self.active_mode == selected_mode:
            self.active_mode = self.MODE_NONE
        else:
            self.active_mode = selected_mode

        names = {
            self.MODE_NONE: "OFF",
            self.MODE_TARGET: "TARGET",
            self.MODE_MINUS5: "MINUS5",
            self.MODE_STABLE: "STABLE",
            self.MODE_PLUS5: "PLUS5"
        }
        print("[TOUCH] active move mode:", names[self.active_mode])

    def _move_active_point(self, direction):
        global TARGET_X, MINUS5_X, STABLE_X, PLUS5_X

        if self.active_mode == self.MODE_TARGET:
            old_value = TARGET_X
            TARGET_X = int(clamp(
                TARGET_X + direction * TARGET_MOVE_STEP,
                PIPE_LEFT_X,
                PIPE_RIGHT_X
            ))
            if TARGET_X != old_value:
                print("[TARGET] x={} px".format(TARGET_X))

        elif self.active_mode == self.MODE_MINUS5:
            old_value = MINUS5_X
            MINUS5_X = int(clamp(
                MINUS5_X + direction * CALIBRATION_MOVE_STEP,
                PIPE_LEFT_X,
                PIPE_RIGHT_X
            ))
            if MINUS5_X != old_value:
                print("[-5CM] x={} px".format(MINUS5_X))

        elif self.active_mode == self.MODE_STABLE:
            old_value = STABLE_X
            STABLE_X = int(clamp(
                STABLE_X + direction * CALIBRATION_MOVE_STEP,
                PIPE_LEFT_X,
                PIPE_RIGHT_X
            ))
            if STABLE_X != old_value:
                print("[STABLE] x={} px".format(STABLE_X))

        elif self.active_mode == self.MODE_PLUS5:
            old_value = PLUS5_X
            PLUS5_X = int(clamp(
                PLUS5_X + direction * CALIBRATION_MOVE_STEP,
                PIPE_LEFT_X,
                PIPE_RIGHT_X
            ))
            if PLUS5_X != old_value:
                print("[+5CM] x={} px".format(PLUS5_X))

    def _map_touch(self, touch_x, touch_y):
        return image.resize_map_pos_reverse(
            FRAME_W,
            FRAME_H,
            self.disp.width(),
            self.disp.height(),
            image.Fit.FIT_CONTAIN,
            touch_x,
            touch_y
        )

    def update(self):
        touch_x, touch_y, pressed = self.ts.read()
        now_ms = time.ticks_ms()

        if pressed:
            mapped_x, mapped_y = self._map_touch(touch_x, touch_y)

            if not self.previous_pressed:
                self.press_started_ms = now_ms
                self.last_repeat_ms = now_ms

                selected_mode = self._button_mode_at(mapped_x, mapped_y)
                self.press_on_button = selected_mode != self.MODE_NONE

                if self.press_on_button:
                    self._toggle_mode(selected_mode)
                elif self.active_mode != self.MODE_NONE:
                    direction = -1 if mapped_x < FRAME_W // 2 else 1
                    self._move_active_point(direction)

            elif (
                self.active_mode != self.MODE_NONE and
                not self.press_on_button and
                now_ms - self.press_started_ms >= TOUCH_HOLD_DELAY_MS and
                now_ms - self.last_repeat_ms >= TOUCH_REPEAT_INTERVAL_MS
            ):
                self.last_repeat_ms = now_ms
                direction = -1 if mapped_x < FRAME_W // 2 else 1
                self._move_active_point(direction)

        else:
            self.press_on_button = False

        self.previous_pressed = bool(pressed)

    @staticmethod
    def _draw_button(preview, x, y, w, h, active, text, font_scale):
        color = (0, 190, 0) if active else (110, 110, 110)

        cv2.rectangle(preview, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(
            preview,
            (x, y),
            (x + w, y + h),
            (255, 255, 255),
            1
        )
        cv2.putText(
            preview,
            text,
            (x + 6, y + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    def draw_ui(self, preview):
        # 原中心点按钮。
        self._draw_button(
            preview,
            TARGET_BUTTON_X,
            TARGET_BUTTON_Y,
            TARGET_BUTTON_W,
            TARGET_BUTTON_H,
            self.active_mode == self.MODE_TARGET,
            "LOCK" if self.active_mode == self.MODE_TARGET else "MOVE",
            0.43
        )

        cv2.putText(
            preview,
            "TX:{}px".format(TARGET_X),
            (174, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

        # 320×90下将±5 cm按钮和像素值放在画面底部。
        # 这些内容只画在preview副本上，不参与detector.process(gray)。
        cv2.rectangle(
            preview,
            (0, 46),
            (FRAME_W - 1, FRAME_H - 1),
            (0, 0, 0),
            -1
        )

        # 三组像素值按左、中、右三栏排列，避免文本和按钮重叠。
        cv2.putText(
            preview,
            "-5:{}px".format(MINUS5_X),
            (4, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            MINUS5_CROSS_COLOR,
            1,
            cv2.LINE_AA
        )
        cv2.putText(
            preview,
            "ST:{}px".format(STABLE_X),
            (117, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            STABLE_CROSS_COLOR,
            1,
            cv2.LINE_AA
        )
        cv2.putText(
            preview,
            "+5:{}px".format(PLUS5_X),
            (225, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            PLUS5_CROSS_COLOR,
            1,
            cv2.LINE_AA
        )

        self._draw_button(
            preview,
            MINUS5_BUTTON_X,
            MINUS5_BUTTON_Y,
            MINUS5_BUTTON_W,
            MINUS5_BUTTON_H,
            self.active_mode == self.MODE_MINUS5,
            "-5 LOCK" if self.active_mode == self.MODE_MINUS5 else "-5 MOVE",
            0.34
        )
        self._draw_button(
            preview,
            STABLE_BUTTON_X,
            STABLE_BUTTON_Y,
            STABLE_BUTTON_W,
            STABLE_BUTTON_H,
            self.active_mode == self.MODE_STABLE,
            "ST LOCK" if self.active_mode == self.MODE_STABLE else "ST MOVE",
            0.34
        )
        self._draw_button(
            preview,
            PLUS5_BUTTON_X,
            PLUS5_BUTTON_Y,
            PLUS5_BUTTON_W,
            PLUS5_BUTTON_H,
            self.active_mode == self.MODE_PLUS5,
            "+5 LOCK" if self.active_mode == self.MODE_PLUS5 else "+5 MOVE",
            0.34
        )


class BallCoordinateUartSender:
    """
    MaixCAM-Pro 向单片机发送钢球坐标和四个横向参考点坐标。

    ------------------------ 固定 18 字节数据帧 ------------------------

    字节序号    名称                  含义
    ------------------------------------------------------------------
    [0]         帧头                  固定 0xAA
    [1]         协议版本              当前固定 0x01
    [2]         状态标志              bit0=球坐标有效
                                      bit1=本帧为真实测量值
                                      bit2=触摸移动模式已开启
                                      bit3~bit7 预留
    [3]         帧序号                0~255 循环递增

    [4]         BALL_X_L              钢球中心 X 低字节
    [5]         BALL_X_H              钢球中心 X 高字节
    [6]         BALL_Y_L              钢球中心 Y 低字节
    [7]         BALL_Y_H              钢球中心 Y 高字节

    [8]         TARGET_X_L            可调目标中心 X 低字节
    [9]         TARGET_X_H            可调目标中心 X 高字节
    [10]        STABLE_X_L            稳定位置十字 X 低字节
    [11]        STABLE_X_H            稳定位置十字 X 高字节

    [12]        MINUS5_X_L            -5 cm 十字 X 低字节
    [13]        MINUS5_X_H            -5 cm 十字 X 高字节
    [14]        PLUS5_X_L             +5 cm 十字 X 低字节
    [15]        PLUS5_X_H             +5 cm 十字 X 高字节

    [16]        校验和                [1]~[15] 相加后取低 8 位
    [17]        帧尾                  固定 0xBB

    ------------------------------------------------------------------

    坐标说明：
    - 所有坐标均为 320×90 图像中的像素绝对坐标；
    - 坐标使用 uint16 小端格式，不能只用一个字节，因为 X 最大可到 320；
    - 例如 X=300=0x012C：
        低字节 BALL_X_L = 0x2C
        高字节 BALL_X_H = 0x01
    - tracker.valid=False 时：
        BALL_X = 0xFFFF
        BALL_Y = 0xFFFF
        状态 bit0 = 0
    - tracker.valid=True、tracker.measured=False 时：
        发送跟踪器短时预测坐标；
        状态 bit0 = 1、bit1 = 0。
    - STABLE_X、MINUS5_X 和 PLUS5_X 始终发送当前手动标定后的
      横轴像素坐标，均为 uint16 小端格式；
    - 原帧中的 TARGET_Y 字段已替换为 STABLE_X，帧长、字节位置、
      校验规则和其余字段保持不变。
    """

    def __init__(self):
        self.serial = None
        self.enabled = False
        self.frame_sequence = 0
        self.last_send_ms = 0
        self.send_count = 0
        self.error_count = 0

        if not ENABLE_UART_SEND:
            print("[UART] disabled by configuration")
            return

        try:
            # 初始化方式直接参考用户提供的 zhonxinweishibie.py。
            self.serial = uart.UART(
                UART_DEVICE,
                UART_BAUDRATE
            )
            self.enabled = True

            print(
                "[UART] opened: device={} baud={} frame={}B interval={}ms"
                .format(
                    UART_DEVICE,
                    UART_BAUDRATE,
                    UART_FRAME_LENGTH,
                    UART_SEND_INTERVAL_MS
                )
            )
        except Exception as error:
            # 串口初始化失败时只关闭发送功能，不中断钢球识别。
            self.serial = None
            self.enabled = False
            print("[UART] initialization failed:", error)

    @staticmethod
    def _uint16_to_le(value):
        """
        将 Python int 转换为 uint16 小端序的两个字节。

        返回：
            low_byte, high_byte
        """
        value = int(value) & 0xFFFF
        return value & 0xFF, (value >> 8) & 0xFF

    @staticmethod
    def _coord_to_uint16(value, minimum, maximum):
        """
        将 tracker 中的浮点坐标转换成可发送的像素整数：
        1. 四舍五入；
        2. 限制在图像合法范围；
        3. 转为 Python int，供 bytearray 使用。
        """
        return int(round(clamp(
            float(value),
            minimum,
            maximum
        )))

    @staticmethod
    def _build_status(tracker, touch_controller):
        status = 0

        # bit0：当前是否有可用球坐标。
        if tracker.valid:
            status |= 0x01

        # bit1：当前坐标是否由本帧真实检测得到。
        # 若为 0 且 bit0 为 1，表示短时预测坐标。
        if tracker.valid and tracker.measured:
            status |= 0x02

        # bit2：触摸中心点移动模式是否开启。
        if (
            touch_controller is not None and
            touch_controller.move_mode
        ):
            status |= 0x04

        return status

    def _build_packet(self, tracker, touch_controller):
        """
        根据当前跟踪结果构造完整 18 字节数据帧。
        """
        status = self._build_status(
            tracker,
            touch_controller
        )

        if tracker.valid:
            ball_x = self._coord_to_uint16(
                tracker.x,
                0,
                FRAME_W - 1
            )
            ball_y = self._coord_to_uint16(
                tracker.y,
                0,
                FRAME_H - 1
            )
        else:
            ball_x = UART_INVALID_COORD
            ball_y = UART_INVALID_COORD

        # TARGET_X 会被触摸功能实时修改。
        target_x = self._coord_to_uint16(
            TARGET_X,
            0,
            FRAME_W - 1
        )
        # 原目标中心Y字段不参与控制，现改为发送稳定位置十字X坐标。
        stable_x = self._coord_to_uint16(
            STABLE_X,
            0,
            FRAME_W - 1
        )

        minus5_x = self._coord_to_uint16(
            MINUS5_X,
            0,
            FRAME_W - 1
        )
        plus5_x = self._coord_to_uint16(
            PLUS5_X,
            0,
            FRAME_W - 1
        )

        ball_x_l, ball_x_h = self._uint16_to_le(ball_x)
        ball_y_l, ball_y_h = self._uint16_to_le(ball_y)
        target_x_l, target_x_h = self._uint16_to_le(target_x)
        stable_x_l, stable_x_h = self._uint16_to_le(stable_x)
        minus5_x_l, minus5_x_h = self._uint16_to_le(minus5_x)
        plus5_x_l, plus5_x_h = self._uint16_to_le(plus5_x)

        packet = bytearray([
            UART_FRAME_HEADER,          # [0]  0xAA
            UART_PROTOCOL_VERSION,      # [1]  协议版本
            status,                     # [2]  状态标志
            self.frame_sequence,        # [3]  帧序号

            ball_x_l,                   # [4]  钢球 X 低字节
            ball_x_h,                   # [5]  钢球 X 高字节
            ball_y_l,                   # [6]  钢球 Y 低字节
            ball_y_h,                   # [7]  钢球 Y 高字节

            target_x_l,                 # [8]  目标 X 低字节
            target_x_h,                 # [9]  目标 X 高字节
            stable_x_l,                 # [10] 稳定位置 X 低字节
            stable_x_h,                 # [11] 稳定位置 X 高字节

            minus5_x_l,                 # [12] -5 cm X低字节
            minus5_x_h,                 # [13] -5 cm X高字节
            plus5_x_l,                  # [14] +5 cm X低字节
            plus5_x_h,                  # [15] +5 cm X高字节

            0x00,                       # [16] 校验和，稍后填写
            UART_FRAME_TAIL             # [17] 0xBB
        ])

        # 校验和不包含帧头、校验和自身和帧尾。
        packet[16] = sum(packet[1:16]) & 0xFF

        return packet

    def send_if_due(self, tracker, touch_controller):
        """
        到达发送周期后发送一帧。

        此函数放在 detector.process() 之后调用，因此：
        - 不改变识别输入图像；
        - 不改变 FastTracker/FastBallDetector；
        - 串口发送失败不会中断识别；
        - 每帧最多写入 18 字节，对 115200 波特率负担很小。
        """
        if not self.enabled or self.serial is None:
            return

        now_ms = time.ticks_ms()

        if now_ms - self.last_send_ms < UART_SEND_INTERVAL_MS:
            return

        self.last_send_ms = now_ms

        packet = self._build_packet(
            tracker,
            touch_controller
        )

        try:
            # 与参考代码一致，将 bytearray 转成 bytes 后写入 UART。
            self.serial.write(bytes(packet))

            self.frame_sequence = (
                self.frame_sequence + 1
            ) & 0xFF
            self.send_count += 1

        except Exception as error:
            self.error_count += 1

            # 避免故障时每帧打印，影响识别帧率。
            if self.error_count == 1 or self.error_count % 100 == 0:
                print(
                    "[UART] write failed count={}: {}".format(
                        self.error_count,
                        error
                    )
                )

    def close(self):
        if self.serial is None:
            return

        try:
            # 某些 MaixPy UART 对象提供 close()，没有时忽略即可。
            self.serial.close()
        except Exception:
            pass

        self.serial = None
        self.enabled = False
        print(
            "[UART] closed, sent={} errors={}".format(
                self.send_count,
                self.error_count
            )
        )


class StageProfiler:
    """按 1 秒窗口统计各阶段平均耗时。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = 0
        self.read_total = 0
        self.detect_total = 0
        self.display_total = 0
        self.window_start = time.ticks_ms()

    def add(self, read_ms, detect_ms, display_ms):
        self.frames += 1
        self.read_total += read_ms
        self.detect_total += detect_ms
        self.display_total += display_ms

    def ready(self):
        return time.ticks_ms() - self.window_start >= PRINT_INTERVAL_MS

    def report(self, tracker, detector):
        elapsed_ms = max(
            1,
            time.ticks_ms() - self.window_start
        )

        fps = self.frames * 1000.0 / elapsed_ms
        divisor = max(1, self.frames)

        if tracker.valid:
            error_px = float(TARGET_X) - tracker.x
            error_cm = error_px / PX_PER_CM
            state = "FOUND" if tracker.measured else "PRED"

            ball_text = (
                "state={} x={:.2f} err={:+.2f}px/{:+.3f}cm "
                "conf={:.2f}"
            ).format(
                state,
                tracker.x,
                error_px,
                error_cm,
                tracker.confidence
            )
        else:
            ball_text = "state=LOST"

        print(
            "[PERF] fps={:.1f} read={:.2f}ms detect={:.2f}ms "
            "display_avg={:.2f}ms | peak={:.2f} snr={:.2f} "
            "unique={:.2f} | {}".format(
                fps,
                self.read_total / divisor,
                self.detect_total / divisor,
                self.display_total / divisor,
                detector.last_peak,
                detector.last_snr,
                detector.last_uniqueness,
                ball_text
            )
        )

        self.reset()



MJPEG_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>MaixCAM-Pro Steel Ball</title>
<style>
html,body {
    margin: 0;
    width: 100%;
    height: 100%;
    background: #000;
    overflow: hidden;
}
body {
    display: flex;
    align-items: center;
    justify-content: center;
}
img {
    width: 100vw;
    height: auto;
    max-height: 100vh;
    object-fit: contain;
    image-rendering: auto;
}
</style>
</head>
<body>
<img src="/stream" alt="MaixCAM-Pro MJPEG Stream">
</body>
</html>"""


def start_mjpeg():
    """
    启动MaixPy内置HTTP JPEG服务器。

    浏览器地址：
        http://MaixCAM-IP:8000
    原始流地址：
        http://MaixCAM-IP:8000/stream
    """
    stream = http.JpegStreamer(
        "",
        MJPEG_PORT,
        MJPEG_CLIENT_NUMBER
    )
    stream.set_html(MJPEG_HTML)
    stream.start()

    print(
        "[MJPEG] browser: http://<MaixCAM-IP>:{}".format(
            MJPEG_PORT
        )
    )
    print(
        "[MJPEG] stream : http://<MaixCAM-IP>:{}/stream".format(
            MJPEG_PORT
        )
    )
    print(
        "[MJPEG] {}x{} quality={} every={} frame(s)".format(
            MJPEG_W,
            MJPEG_H,
            MJPEG_JPEG_QUALITY,
            MJPEG_EVERY_N_FRAME
        )
    )

    return stream

def set_manual_exposure_if_needed(cam):
    if MANUAL_EXPOSURE_US <= 0:
        print("[ISP] auto exposure")
        return

    try:
        cam.exp_mode(camera.AeMode.Manual)
        cam.exposure(MANUAL_EXPOSURE_US)
        cam.gain(MANUAL_GAIN)

        print(
            "[ISP] manual exposure={}us gain={}".format(
                MANUAL_EXPOSURE_US,
                MANUAL_GAIN
            )
        )
    except Exception as error:
        print("[ISP] manual exposure failed:", error)


def draw_cross(frame, center, color, size=12, thickness=1):
    cv2.drawMarker(
        frame,
        center,
        color,
        markerType=cv2.MARKER_CROSS,
        markerSize=size,
        thickness=thickness
    )


def make_browser_preview(gray_frame, tracker):
    """
    生成320×90带标记基础画面；MJPEG发送前再整体放大到640×180。

    只绘制：
    1. 钢球圆圈和钢球中心十字；
    2. TARGET_X中心十字；
    3. -5 cm十字；
    4. 稳定位置十字；
    5. +5 cm十字。

    不绘制：
    - ROI与检测带；
    - 摆杆端点；
    - 按钮；
    - 像素文字；
    - FPS、误差、置信度等文字。

    该函数使用刚刚参与 detector.process(gray) 的同一张 gray，
    并立即读取该帧对应的 tracker 状态。因此JPEG中的真实图像
    和虚拟标记属于同一主循环时刻，不存在RTSP+UDP双通道错位。
    """
    browser = cv2.cvtColor(
        gray_frame,
        cv2.COLOR_GRAY2BGR
    )

    # 原目标中心。
    draw_cross(
        browser,
        (TARGET_X, PIPE_CENTER_Y),
        (0, 255, 255),
        size=16,
        thickness=2
    )

    # -5 cm、稳定位置与+5 cm标定十字。
    draw_cross(
        browser,
        (MINUS5_X, PIPE_CENTER_Y),
        MINUS5_CROSS_COLOR,
        size=CALIBRATION_CROSS_SIZE,
        thickness=2
    )
    draw_cross(
        browser,
        (STABLE_X, PIPE_CENTER_Y),
        STABLE_CROSS_COLOR,
        size=STABLE_CROSS_SIZE,
        thickness=2
    )
    draw_cross(
        browser,
        (PLUS5_X, PIPE_CENTER_Y),
        PLUS5_CROSS_COLOR,
        size=CALIBRATION_CROSS_SIZE,
        thickness=2
    )

    # 钢球位置。
    if tracker.valid:
        ball_x = int(round(clamp(
            tracker.x,
            0,
            FRAME_W - 1
        )))
        ball_y = int(round(clamp(
            tracker.y,
            0,
            FRAME_H - 1
        )))
        ball_r = max(
            3,
            int(round(tracker.radius))
        )

        circle_color = (
            (0, 255, 0)
            if tracker.measured
            else (0, 165, 255)
        )

        cv2.circle(
            browser,
            (ball_x, ball_y),
            ball_r,
            circle_color,
            1,
            cv2.LINE_AA
        )
        draw_cross(
            browser,
            (ball_x, ball_y),
            (0, 0, 255),
            size=10,
            thickness=1
        )

    return browser


def make_preview(gray_frame, tracker, detector, loop_fps, touch_controller):
    """
    显示只在每 N 帧调用一次，因此可以使用彩色预览而不拖慢识别循环。
    """
    preview = cv2.cvtColor(
        gray_frame,
        cv2.COLOR_GRAY2BGR
    )

    # 完整 ROI。
    cv2.rectangle(
        preview,
        (ROI_X, ROI_Y),
        (ROI_X + ROI_W, ROI_Y + ROI_H),
        (255, 120, 0),
        1
    )

    # 有效检测带。
    cv2.rectangle(
        preview,
        (ROI_X, ROI_Y + BAND_Y0),
        (ROI_X + ROI_W, ROI_Y + BAND_Y1),
        (0, 0, 255),
        1
    )

    # 摆杆端点和目标中心。
    cv2.line(
        preview,
        (PIPE_LEFT_X, PIPE_CENTER_Y - 15),
        (PIPE_LEFT_X, PIPE_CENTER_Y + 15),
        (255, 0, 255),
        1
    )
    cv2.line(
        preview,
        (PIPE_RIGHT_X, PIPE_CENTER_Y - 15),
        (PIPE_RIGHT_X, PIPE_CENTER_Y + 15),
        (255, 0, 255),
        1
    )

    draw_cross(
        preview,
        (TARGET_X, PIPE_CENTER_Y),
        (0, 255, 255),
        size=16,
        thickness=1
    )

    # -5 cm、稳定位置和+5 cm手动标定十字。
    draw_cross(
        preview,
        (MINUS5_X, PIPE_CENTER_Y),
        MINUS5_CROSS_COLOR,
        size=CALIBRATION_CROSS_SIZE,
        thickness=1
    )
    draw_cross(
        preview,
        (STABLE_X, PIPE_CENTER_Y),
        STABLE_CROSS_COLOR,
        size=STABLE_CROSS_SIZE,
        thickness=1
    )
    draw_cross(
        preview,
        (PLUS5_X, PIPE_CENTER_Y),
        PLUS5_CROSS_COLOR,
        size=CALIBRATION_CROSS_SIZE,
        thickness=1
    )

    state_text = "LOST"
    error_px = 0.0
    error_cm = 0.0

    if tracker.valid:
        ball_x = int(round(tracker.x))
        ball_y = int(round(tracker.y))
        ball_r = max(3, int(round(tracker.radius)))

        if tracker.measured:
            state_text = "FOUND"
            circle_color = (0, 255, 0)
        else:
            state_text = "PRED"
            circle_color = (0, 165, 255)

        cv2.circle(
            preview,
            (ball_x, ball_y),
            ball_r,
            circle_color,
            1,
            cv2.LINE_AA
        )

        draw_cross(
            preview,
            (ball_x, ball_y),
            (0, 0, 255),
            size=10,
            thickness=1
        )

        error_px = float(TARGET_X) - tracker.x
        error_cm = error_px / PX_PER_CM

    # 320×90画面高度较小，顶部状态区压缩为一行，
    # 避免覆盖位于y=35附近的目标和±5cm十字。
    cv2.rectangle(
        preview,
        (0, 0),
        (FRAME_W - 1, 20),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        preview,
        "FPS:{:.1f} {} C:{:.2f} E:{:+.1f}px".format(
            loop_fps,
            state_text,
            tracker.confidence,
            error_px
        ),
        (5, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    if touch_controller is not None:
        touch_controller.draw_ui(preview)

    if SHOW_RESPONSE_GRAPH:
        graph_h = 20
        graph_y0 = FRAME_H - graph_h - 2

        cv2.rectangle(
            preview,
            (ROI_X, graph_y0),
            (ROI_X + ROI_W - 1, FRAME_H - 2),
            (0, 0, 0),
            -1
        )

        response = detector.last_response
        max_value = float(np.max(response))

        if max_value > 1e-3:
            normalized = response / max_value

            previous_point = None
            for x in range(0, ROI_W, 2):
                y = int(
                    graph_y0 + graph_h - 2 -
                    normalized[x] * (graph_h - 4)
                )
                point = (ROI_X + x, y)

                if previous_point is not None:
                    cv2.line(
                        preview,
                        previous_point,
                        point,
                        (0, 255, 0),
                        1
                    )

                previous_point = point

    return preview


def main():
    print("[INIT] sensor:", camera.get_device_name())
    print(
        "[INIT] detect={}x{} grayscale; browser MJPEG={}x{}".format(
            FRAME_W,
            FRAME_H,
            MJPEG_W,
            MJPEG_H
        )
    )

    # 从摄像头开始直接使用中心裁剪后的320×90灰度识别通道。
    # 不再创建640×360 RTSP主通道，减少无用带宽和编码资源。
    detect_cam = camera.Camera(
        FRAME_W,
        FRAME_H,
        image.Format.FMT_GRAYSCALE,
        fps=CAMERA_FPS,
        buff_num=CAMERA_BUFF_NUM
    )

    detect_cam.hmirror(H_MIRROR)
    detect_cam.vflip(V_FLIP)

    # 保留原本地屏幕和 MaixVision 显示。
    disp = display.Display() if ENABLE_DISPLAY else None

    touch_controller = (
        TargetTouchController(disp)
        if ENABLE_DISPLAY and ENABLE_TARGET_TOUCH
        else None
    )

    detector = FastBallDetector()
    profiler = StageProfiler()

    # UART帧长度、发送周期和调用位置不变；仅[10]~[11]改发STABLE_X。
    uart_sender = BallCoordinateUartSender()

    # 仍调用原曝光配置函数，只把对象改为 RTSP 主摄像头通道。
    set_manual_exposure_if_needed(detect_cam)

    # 本地屏幕仍保留原完整预览。
    if ENABLE_DISPLAY:
        try:
            display.set_trans_image_quality(70)
        except Exception as error:
            print("[DISPLAY] quality setting skipped:", error)

    # 浏览器MJPEG服务。
    mjpeg_stream = start_mjpeg()

    print("[RUN] detector + touch + UART + browser MJPEG started")
    print("[RUN] browser marks: ball + target + minus5 + stable + plus5")
    print(
        "[CAL] ROI=({}, {}, {}, {}), band=({}, {}), pipe=({}, {})".format(
            ROI_X,
            ROI_Y,
            ROI_W,
            ROI_H,
            BAND_Y0,
            BAND_Y1,
            PIPE_LEFT_X,
            PIPE_RIGHT_X
        )
    )
    print(
        "[DISPLAY] enabled={}, update every {} frame(s)".format(
            ENABLE_DISPLAY,
            DISPLAY_EVERY_N
        )
    )

    frame_index = 0
    loop_window_start = time.ticks_ms()
    loop_window_frames = 0
    loop_fps = 0.0
    read_fail_count = 0
    mjpeg_error_count = 0

    try:
        while not app.need_exit():
            read_start = time.ticks_ms()

            try:
                gray_maix = detect_cam.read()
            except Exception as error:
                read_fail_count += 1

                if read_fail_count == 1 or read_fail_count % 30 == 0:
                    print(
                        "[CAM] read retry {}: {}".format(
                            read_fail_count,
                            error
                        )
                    )

                time.sleep_ms(5)
                continue

            read_fail_count = 0
            read_end = time.ticks_ms()

            # 原灰度图零拷贝转换代码。
            gray = image.image2cv(
                gray_maix,
                ensure_bgr=False,
                copy=False
            )

            # 原维度兼容代码。
            if len(gray.shape) == 3:
                gray = gray[:, :, 0]

            # ---------------- 原识别逻辑：完全保留 ----------------
            detect_start = time.ticks_ms()
            tracker = detector.process(gray)
            detect_end = time.ticks_ms()

            # ---------------- 原触摸按钮逻辑：完全保留 ----------------
            if touch_controller is not None:
                touch_controller.update()

            # -------- UART调用位置保留；帧[10]~[11]现发送STABLE_X --------
            uart_sender.send_if_due(
                tracker,
                touch_controller
            )
            # --------------------------------------------------------

            frame_index += 1
            loop_window_frames += 1

            now_ms = time.ticks_ms()
            window_elapsed = now_ms - loop_window_start

            if window_elapsed >= 500:
                loop_fps = (
                    loop_window_frames * 1000.0 /
                    max(1, window_elapsed)
                )
                loop_window_frames = 0
                loop_window_start = now_ms

            display_ms = 0

            # 浏览器画面使用当前识别帧和当前tracker结果立即合成。
            # 图像与标记编码在同一张JPEG中，不使用独立坐标通道。
            if frame_index % MJPEG_EVERY_N_FRAME == 0:
                mjpeg_start = time.ticks_ms()

                try:
                    browser_preview = make_browser_preview(
                        gray,
                        tracker
                    )

                    # 识别、跟踪、触摸和UART仍基于320×90。
                    # 这里将“真实图像+钢球标记+四个参考十字”
                    # 作为一张完整画面统一放大到640×180，
                    # 所以图像和全部虚拟标记不会发生比例或位置错位。
                    browser_preview_upscaled = cv2.resize(
                        browser_preview,
                        (MJPEG_W, MJPEG_H),
                        interpolation=MJPEG_RESIZE_INTERPOLATION
                    )

                    browser_maix = image.cv2image(
                        browser_preview_upscaled,
                        bgr=True,
                        copy=True
                    )

                    browser_jpeg = browser_maix.to_jpeg(
                        MJPEG_JPEG_QUALITY
                    )

                    mjpeg_stream.write(browser_jpeg)

                except Exception as error:
                    mjpeg_error_count += 1

                    # 网络或JPEG失败不能中断识别与UART。
                    if (
                        mjpeg_error_count == 1 or
                        mjpeg_error_count % 100 == 0
                    ):
                        print(
                            "[MJPEG] write failed count={}: {}".format(
                                mjpeg_error_count,
                                error
                            )
                        )

                display_ms += (
                    time.ticks_ms() - mjpeg_start
                )

            # 原本地屏幕/MaixVision显示逻辑保持不变。
            if (
                ENABLE_DISPLAY and
                frame_index % DISPLAY_EVERY_N == 0
            ):
                display_start = time.ticks_ms()

                preview = make_preview(
                    gray,
                    tracker,
                    detector,
                    loop_fps,
                    touch_controller
                )

                preview_maix = image.cv2image(
                    preview,
                    bgr=True,
                    copy=True
                )

                disp.show(preview_maix)

                display_ms += (
                    time.ticks_ms() - display_start
                )

            profiler.add(
                read_end - read_start,
                detect_end - detect_start,
                display_ms
            )

            if profiler.ready():
                profiler.report(
                    tracker,
                    detector
                )

    finally:
        # 先停止HTTP MJPEG，再释放摄像头和其他资源。
        try:
            mjpeg_stream.stop()
        except Exception:
            pass

        try:
            uart_sender.close()
        except Exception:
            pass

        try:
            detect_cam.close()
        except Exception:
            pass

        try:
            if disp is not None:
                disp.close()
        except Exception:
            pass

        print("[EXIT] detector, UART and MJPEG stopped")


if __name__ == "__main__":
    main()
