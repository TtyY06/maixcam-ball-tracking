# 四十字版：320×90识别 + 640×180 MJPEG

## 数据链路

```text
摄像头采集：320×90灰度
钢球识别：320×90
跟踪坐标：320×90
四个参考十字坐标：320×90
触摸映射：320×90
UART坐标：320×90
本地屏幕预览：320×90
浏览器MJPEG：640×180
```

## 修改方法

程序先在320×90基础画面上绘制：

- 钢球圆圈和钢球中心十字；
- TARGET中心十字；
- -5 cm十字；
- STABLE稳定位置十字；
- +5 cm十字。

然后在JPEG编码前，将整张带标记画面统一执行2倍放大：

```python
browser_preview_upscaled = cv2.resize(
    browser_preview,
    (MJPEG_W, MJPEG_H),
    interpolation=cv2.INTER_NEAREST
)
```

图像和所有标记一起放大，不会发生比例或位置错位。

## 保持不变

- FRAME_W=320；
- FRAME_H=90；
- CAMERA_FPS=60；
- ROI和BAND参数；
- FastTracker；
- FastBallDetector；
- 四十字触摸控制；
- STABLE_X功能；
- UART固定18字节协议；
- UART [10]~[11]仍发送STABLE_X；
- 本地make_preview；
- MJPEG质量70；
- MJPEG_EVERY_N_FRAME=3。

## 注意

640×180的像素数量是320×90的4倍，因此JPEG编码和Wi-Fi负载会增加。放大只改善浏览器观察尺寸，不会增加真实细节，也不会提高或降低识别精度。
