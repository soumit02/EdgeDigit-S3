# =====================================================================
# Post-training verification + export of test images for ESP32
# First run mnist_cnn_esp32.py to create mnist_cnn.keras and mnist_cnn_int8.tflite
# Run in Colab:  !python check_and_export.py
# =====================================================================
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ---- 1. Load data and model ----
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()   # x_test: uint8 (N,28,28)
x_float = (x_test.astype("float32") / 255.0)[..., None]
model = keras.models.load_model("mnist_cnn.keras")

interp = tf.lite.Interpreter(model_path="mnist_cnn_int8.tflite")
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
in_scale, in_zp = inp["quantization"]


def int8_predict(img_uint8):
    """One 28x28 uint8 image -> (INT8 output vector). ESP32 does the same calculation."""
    x = img_uint8.astype("float32")[None, ..., None] / 255.0
    q = np.round(x / in_scale + in_zp).astype(np.int8)
    interp.set_tensor(inp["index"], q)
    interp.invoke()
    return interp.get_tensor(out["index"])[0].astype(np.int8)


# ---- 2. FP32 vs INT8 on the whole test set (all images) ----
fp32_pred = np.argmax(model.predict(x_float, batch_size=256, verbose=0), axis=1)
int8_out = np.array([int8_predict(img) for img in x_test])
int8_pred = np.argmax(int8_out, axis=1)

n = len(y_test)
acc_fp32 = np.mean(fp32_pred == y_test)
acc_int8 = np.mean(int8_pred == y_test)
print(f"Test images          : {n}")
print(f"FP32 accuracy        : {acc_fp32:.4f}  (wrong: {np.sum(fp32_pred != y_test)})")
print(f"INT8 accuracy        : {acc_int8:.4f}  (wrong: {np.sum(int8_pred != y_test)})")
print(f"Models disagree on   : {np.sum(fp32_pred != int8_pred)} images")
print("\nPer-digit INT8 accuracy:")
for d in range(10):
    m = y_test == d
    print(f"  {d}: {np.mean(int8_pred[m] == d):.4f}  ({m.sum()} images)")

# ---- 3. "Golden test" file for ESP32: first image of each digit ----
idx = [int(np.where(y_test == d)[0][0]) for d in range(10)]
lines = ["// Auto-generated: test_samples.h", "#pragma once", "#define NUM_TEST_SAMPLES 10"]
lines.append("static const unsigned char test_images[10][784] = {")
for i in idx:
    lines.append("  {" + ",".join(str(int(v)) for v in x_test[i].reshape(-1)) + "},")
lines.append("};")
lines.append("static const signed char test_labels[10] = {" + ",".join(str(int(y_test[i])) for i in idx) + "};")
lines.append("static const signed char pc_int8_pred[10] = {" + ",".join(str(int(int8_pred[i])) for i in idx) + "};")
lines.append("static const signed char pc_int8_output[10][10] = {")
for i in idx:
    lines.append("  {" + ",".join(str(int(v)) for v in int8_out[i]) + "},")
lines.append("};")
with open("test_samples.h", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\ntest_samples.h created (10 images)")
print("Input  scale/zero_point:", in_scale, in_zp)
print("Output scale/zero_point:", out["quantization"])