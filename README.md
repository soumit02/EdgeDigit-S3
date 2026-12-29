# EdgeDigit-S3

**On-device handwritten digit recognition on an ESP32-S3: camera -> TinyML (TensorFlow Lite Micro) -> live Wi-Fi dashboard. No cloud, no internet, no PC needed at run time.**

![MCU](https://img.shields.io/badge/MCU-ESP32--S3%20(N16R8)-blue)
![Framework](https://img.shields.io/badge/framework-ESP--IDF%20v6.1.1-red)
![ML](https://img.shields.io/badge/TinyML-TFLite%20Micro%20%2B%20ESP--NN-orange)
![Model](https://img.shields.io/badge/model-INT8%20CNN%2C%2031.7%20KB-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

<p align="center">
  <img src="docs/images/dashboard_digit5.png" alt="Live dashboard recognising a handwritten 5" width="90%">
</p>

> Status: **working prototype.** The full pipeline (training, INT8 quantization, deployment, camera, preprocessing, web dashboard) runs on the board.
> Accuracy on live handwriting has **not yet been measured on a large sample** (see [Evaluation](#evaluation-protocol)); the numbers below are labelled as *measured* or *to be measured*.

---

## Table of contents
1. [Overview](#overview)
2. [Demo](#demo)
3. [Key features](#key-features)
4. [Real-world applications](#real-world-applications)
5. [Hardware](#hardware)
6. [Tech stack, libraries and frameworks](#tech-stack-libraries-and-frameworks)
7. [System architecture](#system-architecture)
8. [Machine-learning model](#machine-learning-model)
9. [Results and benchmarks](#results-and-benchmarks)
10. [Repository structure](#repository-structure)
11. [How to run this project](#how-to-run-this-project)
12. [Using the web dashboard](#using-the-web-dashboard)
13. [Evaluation protocol](#evaluation-protocol)
14. [Known limitations](#known-limitations)
15. [Roadmap](#roadmap)
16. [Troubleshooting](#troubleshooting)
17. [License and acknowledgements](#license-and-acknowledgements)

---

## Overview

EdgeDigit-S3 is an **edge-AI vision system** that recognises a single handwritten digit (0-9) shown to a camera, entirely on a low-cost microcontroller.

1. A small CNN is trained on MNIST in Google Colab, **quantized to INT8** (31.7 KB) and embedded in the firmware.
2. The ESP32-S3 captures frames from an OV3660 camera, cuts out a square region, and converts it to the **MNIST format** (28x28, white digit on black, centred) with a custom C++ preprocessing pipeline.
3. TensorFlow Lite Micro runs the model on the chip (about 13 ms per inference).
4. The board creates its **own Wi-Fi hotspot** and serves a **web dashboard**: live camera view with the region of interest, the exact 28x28 image the model sees, the prediction with per-class confidence, and controls to tune the pipeline.
5. The dashboard can **save labelled 28x28 samples** and download them, so a personal dataset for fine-tuning can be collected with the *same* preprocessing the model sees on the device.

The project documents the full TinyML workflow, including the practical problems of moving from a benchmark dataset to a real camera (orientation, lighting, pen thickness, memory budget, latency).

## Demo

| Digit | Dashboard |
|---|---|
| 5 (rotated paper, handled by the controls) | <img src="docs/images/dashboard_digit5.png" width="420"> |
| 8 | <img src="docs/images/dashboard_digit8.png" width="420"> |
| 4 | <img src="docs/images/dashboard_digit4.png" width="420"> |
| 3 (neighbouring digits outside the green box are ignored) | <img src="docs/images/dashboard_digit3.png" width="420"> |
| 7 | <img src="docs/images/dashboard_digit7.png" width="420"> |
| 5 in **fast mode** (half-resolution preprocessing, 18 ms instead of 93 ms) | <img src="docs/images/dashboard_fast_mode.png" width="420"> |


## Key features

- **Fully on-device inference** - INT8 CNN, 23,946 parameters, 1.92 M MACs, ~13 ms per inference with the camera and Wi-Fi running.
- **Custom camera preprocessing** (`main/digit_preproc.h`), written as plain C++ so it can also be unit-tested on a PC:
  uneven-light flattening, contrast check, Otsu threshold, pen-stroke thickening, stray-mark removal, "is this a digit?" shape checks, MNIST-style scaling (longest side 20 px) and centre-of-mass centring.
- **Self-hosted web dashboard** over a Wi-Fi access point (works offline): live view, ROI box, model input, probabilities, timing.
- **Live tuning without re-flashing**: rotate / mirror / flip, pen thickness, box size, ink polarity, contrast threshold, speed mode.
- **Answer smoothing** (exponential moving average over frames) and a "stable for N frames" indicator.
- **Speed mode**: half-resolution preprocessing, **~5x faster** (93 ms -> 18 ms, measured on the board).
- **Built-in dataset collection**: press the true label to store the 28x28 image the model saw; scoreboard shows running accuracy; download as JSON.
- **Start-up self-test**: 10 stored MNIST images are run on the board and compared with the PC results (10/10 identical answers).
- **Explicit memory design**: model in Flash, tensor arena in internal SRAM, camera frames and image work buffers in PSRAM (see the memory map below).

## Real-world applications

This repository is a proof of concept for the technique; the same pipeline pattern (camera -> light-weight CNN -> local decision) applies to:

- Reading digits from **utility meters, scoreboards or handwritten forms** at the edge
- **Assistive devices** that read numbers aloud without a cloud connection
- Low-cost **numeric input** for kiosks and classroom/teaching tools
- **Privacy-preserving** vision (images never leave the device)
- A starting point for other small-image classifiers (gestures, banknotes, plant-leaf conditions) by swapping the model and the preprocessing

## Hardware

| Item | Details |
|---|---|
| Board | ESP32-S3-WROOM-1 **N16R8** camera development board (dual-core Xtensa LX7 @ 240 MHz, 16 MB flash, 8 MB octal PSRAM, Wi-Fi 2.4 GHz, BLE 5) |
| Camera | **OV3660** (3 MP, manual-focus lens) on the board's FPC connector |
| USB | Two USB-C ports: `USB-UART` (flash and serial monitor) and `USB-OTG` |
| Power | USB 5 V |
| Other | microSD slot present, not used in this project |

<p>
  <img src="docs/images/board_front.jpg" width="300" alt="Board front">
  <img src="docs/images/board_back.jpg" width="300" alt="Board back">
</p>

**Camera pin map** (verified on this board: the OV3660 is detected at boot):

| Signal | GPIO | Signal | GPIO |
|---|---|---|---|
| XCLK | 15 | D4 | 12 |
| SIOD (SDA) | 4 | D5 | 18 |
| SIOC (SCL) | 5 | D6 | 17 |
| D0 | 11 | D7 | 16 |
| D1 | 9 | VSYNC | 6 |
| D2 | 8 | HREF | 7 |
| D3 | 10 | PCLK | 13 |

GPIO 35-37 are used internally by the octal PSRAM and must not be used. Other ESP32-S3 camera boards use different pins: edit the `kPin*` constants in `main/main.cpp`.

## Tech stack, libraries and frameworks

| Layer | Technology |
|---|---|
| Firmware language | C++ (ESP-IDF, FreeRTOS tasks) |
| Framework / SDK | **ESP-IDF v6.1.1** (toolchain `xtensa-esp-elf` GCC 15.2), VS Code + Espressif IDF extension |
| ML runtime | **TensorFlow Lite for Microcontrollers** via [`espressif/esp-tflite-micro`](https://components.espressif.com/components/espressif/esp-tflite-micro) 1.4.4 |
| Optimized kernels | [`espressif/esp-nn`](https://components.espressif.com/components/espressif/esp-nn) 1.6.0 (ESP32-S3 vector instructions) |
| Camera driver | [`espressif/esp32-camera`](https://components.espressif.com/components/espressif/esp32-camera) (exact version pinned in `dependencies.lock`) |
| Networking | ESP-IDF Wi-Fi (SoftAP), lwIP, `esp_http_server` |
| Model training | Python, **TensorFlow / Keras** (Google Colab), NumPy |
| Quantization | TFLite post-training INT8 quantization with a representative dataset |
| Dashboard | Plain HTML + CSS + JavaScript (no external libraries), served from the firmware; browser `localStorage` for samples |
| Tooling | Git, CMake, Ninja (via ESP-IDF) |

## System architecture

```mermaid
flowchart LR
    CAM["OV3660 camera<br/>320x240 RGB565"] --> DMA["SRAM DMA buffer<br/>30 KB"]
    DMA --> FB["Frame buffers x2<br/>PSRAM, 307 KB"]
    FB --> ROI["Centre ROI to grayscale<br/>rotate / half-res option"]
    ROI --> PRE["digit_preproc.h<br/>flatten light, Otsu, clean, centre"]
    PRE --> IN["28x28 INT8 input<br/>inside tensor arena"]
    IN --> NN["TFLite Micro + ESP-NN<br/>weights read from Flash"]
    NN --> SM["Softmax output<br/>EMA smoothing"]
    SM --> STATE["Shared state"]
    FB --> JPG["JPEG for dashboard<br/>every 300 ms"]
    JPG --> HTTP["HTTP server"]
    STATE --> HTTP
    HTTP --> WIFI["Wi-Fi access point<br/>ESP32-DIGIT"]
    WIFI --> BROWSER["Browser dashboard<br/>192.168.4.1"]
    BROWSER -- "/set?key=value" --> HTTP
```

### Memory map (measured from the boot logs)

| Data | Memory | Size |
|---|---|---|
| Program code + model weights (31,728 B) + dashboard HTML | **Flash** (16 MB; app image 1.07 MiB of a 1.5 MB partition) | read-only |
| **Tensor arena** (model activations, input and output tensors) | **Internal SRAM** | 61,440 B reserved, **49,916 B used** |
| Camera DMA buffer | Internal SRAM | 30,720 B |
| Wi-Fi + HTTP server + lwIP | Internal SRAM | about 63 KB |
| Task stack (16 KB), small temporary arrays, 28x28 image | Internal SRAM | - |
| Camera frame buffers (2 x 153,600 B) | **PSRAM** | 307,200 B |
| Image work buffers `gray`, `work`, `tmp` (3 x 36,864 B) | **PSRAM** | 110,592 B |

Rule of thumb used in this project: *small, frequently accessed data (tensor arena) in SRAM; large, less frequently accessed data (camera frames, image work buffers) in PSRAM; constants (weights, HTML) in Flash.* `ARENA_IN_PSRAM` and `kWorkBuffersInPsram` in `main/main.cpp` switch the placement for experiments.

### Preprocessing pipeline (camera -> MNIST-style 28x28)

1. Cut the centre square ROI (default 160x160 of 320x240) and convert RGB565 to grayscale
2. Optional rotation (0/90/180/270) and half-resolution mode
3. Flatten uneven lighting (paper-brightness estimate on a 10x10 grid)
4. Contrast check (reject blank paper / faint ink)
5. Invert so ink is bright, Otsu threshold, binary ink mask
6. Thicken pen strokes (3x3 dilation, adjustable)
7. Remove stray marks (connected parts smaller than 12 % of the largest part)
8. Shape checks: too big, too wide, too solid, too small -> "no digit" instead of a wrong prediction
9. Scale the longest side to 20 px with area averaging, centre by centre of mass inside 28x28 (the way MNIST was built)
10. Quantize with the model's own scale and zero-point (`int8 = pixel - 128` for this model)

## Machine-learning model

| Layer | Output | Parameters |
|---|---|---|
| Input | 28x28x1 | 0 |
| Conv2D 3x3, 16, ReLU | 28x28x16 | 160 |
| MaxPool 2x2 | 14x14x16 | 0 |
| Conv2D 3x3, 32, ReLU | 14x14x32 | 4,640 |
| MaxPool 2x2 | 7x7x32 | 0 |
| Conv2D 3x3, 64, ReLU | 7x7x64 | 18,496 |
| GlobalAveragePooling | 64 | 0 |
| Dropout 0.2 (training only) | 64 | 0 |
| Dense 10 + Softmax | 10 | 650 |
| **Total** | | **23,946** |

- **1,919,872 MACs** per inference; INT8 size **31,728 B** (`.tflite`)
- Trained with augmentation (rotation, shift, zoom, brightness, noise), early stopping on a validation split
- Operators needed on the device: `CONV_2D, MAX_POOL_2D, MEAN, FULLY_CONNECTED, SOFTMAX`
- Quantization parameters: input scale 1/255, zero-point -128; output scale 1/256, zero-point -128

## Results and benchmarks

### Model accuracy (MNIST test set, 10,000 images) - measured

| Model | Accuracy | Errors |
|---|---|---|
| FP32 | 98.71 % | 129 |
| INT8 (deployed) | **98.68 %** | 132 |
| Images where FP32 and INT8 differ | 15 | |

INT8 per-digit accuracy: 0: 99.49 %, 1: 99.30 %, 2: 99.03 %, 3: 99.31 %, 4: 98.98 %, 5: 98.32 %, 6: 98.33 %, 7: 97.47 %, 8: 98.56 %, 9: 97.92 %.

### On-device correctness and speed - measured on the board (240 MHz, ESP-NN on)

| Metric | Value |
|---|---|
| Board vs PC, 10 stored MNIST images | 10/10 identical answers (max output difference 6 int8 units) |
| Inference alone (no camera/Wi-Fi) | 10.8 ms average (about 92 inferences/s) |
| Inference inside the full app (camera + Wi-Fi + dashboard) | 13-14 ms |
| Preprocessing, normal mode (ROI 160, buffers in PSRAM) | 90-93 ms |
| Preprocessing, **fast mode** (half resolution) | **18 ms** (about 5x faster) |
| Frame rate with the dashboard open | 7 fps (normal) / 10 fps (fast) |
| Tensor arena used | 49,916 B of 61,440 B |

All numbers come from the serial log and the dashboard during development. `sdkconfig.defaults` selects `-O2`; re-measure after a clean build of this repository and update the table if your numbers differ.

<!-- TODO(author): re-measure normal/fast preprocessing time, inference time and fps after a clean-clone build. -->

### Live-camera accuracy - to be measured

| Test | Samples | Accuracy |
|---|---|---|
| MNIST model on live handwriting (author, dark pen on white paper) | _fill in_ | _fill in_ |
| After fine-tuning on own samples | _fill in_ | _fill in_ |

Use the dashboard scoreboard (see [Evaluation protocol](#evaluation-protocol)) and paste the numbers here.

## Repository structure

```
EdgeDigit-S3/
|-- CMakeLists.txt            # project file (ESP-IDF)
|-- sdkconfig.defaults        # board settings: 16 MB flash, octal PSRAM, 240 MHz, ...
|-- dependencies.lock         # pinned versions of the downloaded components
|-- main/
|   |-- CMakeLists.txt
|   |-- idf_component.yml     # esp-tflite-micro, esp32-camera
|   |-- main.cpp              # camera, model, Wi-Fi hotspot, web dashboard
|   |-- digit_preproc.h       # camera image -> 28x28 MNIST-style image (PC-testable)
|   |-- ui_helpers.h          # dashboard state / JSON / rotation helpers (PC-testable)
|   |-- model_data.cc         # INT8 model as a C array (generated by training/)
|   `-- test_samples.h        # 10 MNIST images + reference outputs (start-up self-test)
|-- training/
|   |-- mnist_cnn_esp32.py    # train, quantize, export (run in Google Colab)
|   `-- check_and_export.py   # FP32 vs INT8 check + test_samples.h generator
|-- model/
|   `-- mnist_cnn_int8.tflite
|-- data/samples/             # example labelled samples saved from the dashboard
`-- docs/images/              # screenshots and photos used in this README
```

## How to run this project

### 1. Prerequisites
- An **ESP32-S3 N16R8 camera board** with an OV3660 (see [Hardware](#hardware))
- **ESP-IDF v6.1.1** (via the Espressif *ESP-IDF Installation Manager* and the VS Code extension, or the command line)
- A USB data cable connected to the **USB-UART** port
- A phone or laptop with Wi-Fi

### 2. Get the code
```bash
git clone https://github.com/soumit02/EdgeDigit-S3.git
cd EdgeDigit-S3
```
Keep the project in a short path without spaces (for example `E:\esp\EdgeDigit-S3`) because TensorFlow Lite Micro creates long file names.

### 3. Build and flash (ESP-IDF terminal)
```bash
idf.py set-target esp32s3
idf.py build
idf.py -p COM7 flash monitor      # replace COM7 with your port
```
In VS Code: open the folder, choose target `esp32s3`, then use **Build**, **Flash** and **Monitor** in the status bar.
The first build downloads the libraries listed in `main/idf_component.yml` (internet required once).

> `sdkconfig.defaults` enables the 8 MB octal PSRAM (80 MHz), 16 MB flash with a large app partition, 240 MHz and `-O2`. If the monitor shows `Free PSRAM: 0`, delete the generated `sdkconfig` and run `idf.py set-target esp32s3` again.

### 4. Check the serial monitor
Expected start-up lines:
```
Self-test (stored MNIST): 10 / 10 same as PC
Camera sensor PID     : 0x3660 (OV3660 should be 0x3660)
*** WEB PAGE READY ***
```

### 5. Open the dashboard
1. Connect your phone/laptop to Wi-Fi **`ESP32-DIGIT`** (password **`12345678`**, change it in `main/main.cpp` before sharing the device).
2. Open **http://192.168.4.1** in a browser (the phone may warn "no internet"; stay connected).
3. Hold ONE dark handwritten digit on white paper under the camera so that it fills about 60-70 % of the green box.

### 6. (Optional) Re-train the model
1. Open Google Colab, upload `training/mnist_cnn_esp32.py`, run `!python mnist_cnn_esp32.py`
2. Upload `check_and_export.py` and run it to get `test_samples.h` and the FP32-vs-INT8 comparison
3. Copy the generated `model_data.cc` and `test_samples.h` into `main/`, rebuild and flash

## Using the web dashboard

| Control | What it does |
|---|---|
| Camera view + green box | Live frame; the model only sees the area inside the box |
| Model input (28x28) | The exact image given to the model (check that the digit is upright, centred, bright on black) |
| Prediction | Smoothed answer, confidence, probability bar per digit, "same answer for N frames" |
| **Rotate 90 deg** | Turns the content of the box (0/90/180/270) |
| **Mirror left-right / Flip up-down** | Camera sensor orientation |
| **Ink dark/light** | Dark ink on light paper (default) or the opposite |
| **Thinner / Thicker pen** | Stroke thickening level 0-4 (ballpoint: 2-3, marker: 0-1) |
| **Box smaller / bigger** | ROI size 96-192 px |
| **Accept / Reject fainter ink** | Minimum paper-to-ink contrast (20-90) |
| **Speed: normal / fast** | Half-resolution preprocessing (about 5x faster) |
| **Freeze result** | Hold the current result (also used before saving a sample) |
| **0-9 / none** | Save the current 28x28 image with the true label (`none` = not a digit) |
| **Download / Clear samples** | Export labelled samples as JSON / delete them |

Recommended starting point for this board: **Mirror ON, Rotate 0, Flip OFF** (the live view then looks like the paper), box 160 px, pen level 2, min contrast 30-60, dark ink on white paper, even lighting without shadows.

HTTP endpoints used by the page: `GET /` (page), `/state` (JSON), `/frame.jpg` (camera snapshot), `/set?rot=&hm=&vf=&dil=&roi=&dark=&minc=&fast=` (settings).

## Evaluation protocol

1. Fix the settings (orientation, lighting, pen) and write each digit 0-9 at least **10 times** (different shapes and positions).
2. For each attempt press **Freeze result** if needed, then press the **true** digit button. The page stores the 28x28 image and counts a hit when the model agreed.
3. Read the accuracy line and per-digit table; press **Download samples** and keep the JSON.
4. Add a few `none` samples (empty paper, objects, faces) to see how often non-digits are wrongly accepted.
5. Report the numbers in the README table above, with the number of samples and the writer(s).

## Known limitations

- **Closed-set classifier.** The model can only answer 0-9. Shape checks reject many non-digits, but some objects can still be classified as a digit with high confidence (for example a face was read as "9"). A dedicated *"none"* class is on the roadmap.
- **Domain gap.** The model is trained on MNIST only; handwriting and camera images differ from it. Live accuracy must be measured and, if needed, improved by fine-tuning on samples collected with this dashboard.
- **Very thin or faint ink** is rejected ("low contrast") or lost at 320x240 resolution; use a dark, thick pen.
- **One digit at a time**, written large, in the centre box; no multi-digit reading yet.
- **The dashboard is not a true video stream**: the picture refreshes about three times per second.
- **Image work buffers live in slower PSRAM**, and preprocessing (about 90 ms in normal mode) dominates the frame time; fast mode exists for this reason.
- The Wi-Fi hotspot uses a fixed default password; change it for any use outside the lab.
- Tested with one board, one camera module and one writer.

## Roadmap

-  Measure live accuracy on >= 100 samples per digit set and publish the confusion matrix
-  Fine-tune on collected samples (MNIST + own data) and add a **"none" class** (11 outputs)
-  Benchmark `-Og` vs `-O2` builds, work buffers in SRAM vs PSRAM, and ESP-NN on/off
-  Two-core pipeline (capture/JPEG on one core, preprocessing/inference on the other) and a real MJPEG stream
-  Quantization-aware training and a comparison with post-training quantization
-  Multi-digit reading (segmentation) and Bengali digits
-  Power measurement and a battery-powered, motion-triggered mode

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `camera init failed` in the monitor | Check the FPC cable and the pin constants in `main.cpp`; confirm `Free PSRAM` is about 8 MB |
| `Free PSRAM: 0` | Generated `sdkconfig` is stale: delete it and run `idf.py set-target esp32s3` |
| Dashboard shows a broken camera icon | Camera not running; read the serial monitor for the reason |
| Digit appears rotated or mirrored in the 28x28 image | Use Rotate / Mirror / Flip until the 28x28 image shows an upright digit |
| `no digit: low contrast / no ink` | Darker/thicker pen, better light, or **Accept fainter ink** |
| `no digit: digit too big` | Move the camera back or press **Box bigger** |
| Wrong answer although the 28x28 image looks correct | Model limitation (domain gap): collect samples and fine-tune |
| Build error `No such file or directory` with a very long path | Move the project to a shorter path (for example `E:\esp\EdgeDigit-S3`) |

## License and acknowledgements

Released under the [MIT License](LICENSE).

- [Espressif ESP-IDF](https://github.com/espressif/esp-idf), [esp-tflite-micro](https://github.com/espressif/esp-tflite-micro), [esp-nn](https://github.com/espressif/esp-nn) and [esp32-camera](https://github.com/espressif/esp32-camera) (Apache-2.0)
- [TensorFlow Lite for Microcontrollers](https://www.tensorflow.org/lite/microcontrollers)
- The [MNIST database](http://yann.lecun.com/exdb/mnist/) of handwritten digits (LeCun, Cortes, Burges) used for training and for the 10 self-test images

**Author:** Soumit Dey 
