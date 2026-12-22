// Reference check: Google's person detection on the XIAO ESP32-S3 Sense
// =====================================================================
// A model that is DOCUMENTED to run on this chip, deployed with the same
// Arduino core, board and camera as ship_detector, through the TFLite Micro
// library the core ships (esp-tflite-micro). It answers what ship_detector
// cannot answer about itself: are the board, the core and the camera sound?
// (ship_detector itself now runs ESP-DL, not TFLite Micro.)
//
//   - Espressif publishes 54 ms per Invoke() for this model on the ESP32-S3 at
//     240 MHz with ESP-NN, and 2300 ms without it, with the arena in internal
//     RAM (github.com/espressif/esp-tflite-micro, README). Each serial line
//     prints the measured time: near 54 means the core's TFLM uses ESP-NN; near
//     2300 means it runs the reference kernels.
//   - Point the camera at a person: "person" must climb above 0.5. Point it at
//     a wall or cover the lens: it must drop, and the brightness with it. If
//     it does, the camera image reaches the model.
//
// Model: tensorflow/lite/micro/models/person_detect.tflite from tflite-micro,
// 300,568 B, sha256 808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d.
// Input 96x96x1 int8, output [no_person, person]. The preprocessing is the one
// in Espressif's example: the camera delivers 96x96 grayscale and every byte
// is XORed with 0x80 (uint8 -> int8).
//
// Same board settings as ship_detector: Tools > PSRAM > OPI PSRAM.
// Output: serial at 115200 baud, a boot report per stage and one line per
// frame; there are no serial commands and no web server.

#include <Arduino.h>
#include <esp_camera.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "person_model.h"

#define CAMERA_MODEL_XIAO_ESP32S3
#include "camera_pins.h"

constexpr int kSize = 96;
constexpr int kNotPersonIndex = 0;
constexpr int kPersonIndex = 1;
// The example's figure: 100 KB for the tensors plus 60 KB of ESP-NN scratch.
constexpr size_t kArenaSize = 160 * 1024;

tflite::MicroInterpreter* interpreter = nullptr;
bool ready = false;

// Starts the camera at 96x96 grayscale and reports its sensor PID.
bool init_camera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;   config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;   config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;   config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;   config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;     config.pin_pclk  = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;   config.pin_href  = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM; config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;     config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;

  // Straight from the sensor at the model's size: no decode, no resize, so
  // nothing of ship_detector's preprocessing is involved.
  config.pixel_format = PIXFORMAT_GRAYSCALE;
  config.frame_size   = FRAMESIZE_96X96;
  config.fb_count = 2;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;

  const esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[FAIL] camera       esp_camera_init = 0x%x\n", err);
    return false;
  }
  sensor_t* s = esp_camera_sensor_get();
  Serial.printf("[ OK ] camera       96x96 grayscale, sensor PID=0x%04X\n", s ? s->id.PID : 0);
  return true;
}

// Boot: camera, tensor arena, model schema check, op resolver and
// AllocateTensors(); sets `ready` only if every step succeeds.
void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}
  Serial.println("\n=== person_check | reference model from tflite-micro ===");
  Serial.println("built: " __DATE__ " " __TIME__);
  Serial.printf("CPU %u MHz, last reset reason: %d\n", getCpuFrequencyMhz(),
                (int)esp_reset_reason());

  if (!init_camera()) return;

  // Internal RAM first, as in Espressif's measurement; PSRAM only as a fallback,
  // and then the 54 ms no longer apply.
  bool in_sram = true;
  uint8_t* arena = (uint8_t*)heap_caps_malloc(kArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!arena) {
    in_sram = false;
    arena = (uint8_t*)heap_caps_malloc(kArenaSize, MALLOC_CAP_SPIRAM);
  }
  if (!arena) { Serial.println("[FAIL] arena        no memory"); return; }
  Serial.printf("[ OK ] arena        %u B in %s\n", (unsigned)kArenaSize,
                in_sram ? "INTERNAL SRAM" : "PSRAM (slower than the documented setup)");

  const tflite::Model* model = tflite::GetModel(person_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[FAIL] model        schema %u, expected %d\n",
                  (unsigned)model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  // The five operators the example registers.
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddAveragePool2D();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter interp(model, resolver, arena, kArenaSize);
  if (interp.AllocateTensors() != kTfLiteOk) {
    Serial.println("[FAIL] tensors      AllocateTensors() failed");
    return;
  }
  interpreter = &interp;
  const TfLiteTensor* in = interpreter->input(0);
  Serial.printf("[ OK ] tensors      arena_used=%u B | input %dx%dx%d scale=%.6f zp=%d\n",
                (unsigned)interpreter->arena_used_bytes(), in->dims->data[1],
                in->dims->data[2], in->dims->data[3], in->params.scale, in->params.zero_point);
  Serial.println("\nPoint the camera at a person, then at a wall.\n");
  ready = true;
}

// One frame: copy it into the input (uint8 -> int8), Invoke(), and print the
// latency, the mean brightness and both class probabilities.
void loop() {
  if (!ready) { delay(2000); return; }

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { Serial.println("no frame"); delay(100); return; }
  if (fb->len != (size_t)kSize * kSize) {
    Serial.printf("frame %ux%u, %u B: expected 96x96 grayscale\n",
                  fb->width, fb->height, (unsigned)fb->len);
    esp_camera_fb_return(fb);
    delay(500);
    return;
  }

  TfLiteTensor* in = interpreter->input(0);
  uint32_t brightness = 0;
  for (size_t i = 0; i < fb->len; ++i) {
    in->data.int8[i] = (int8_t)(fb->buf[i] ^ 0x80);
    brightness += fb->buf[i];
  }
  brightness /= fb->len;
  esp_camera_fb_return(fb);

  const int64_t t0 = esp_timer_get_time();
  if (interpreter->Invoke() != kTfLiteOk) { Serial.println("Invoke failed"); return; }
  const float invoke_ms = (esp_timer_get_time() - t0) / 1000.0f;

  const TfLiteTensor* out = interpreter->output(0);
  auto prob = [&](int k) { return (out->data.int8[k] - out->params.zero_point) * out->params.scale; };
  const float person = prob(kPersonIndex), no_person = prob(kNotPersonIndex);

  Serial.printf("invoke %7.1f ms (documented: 54 with ESP-NN) | brightness %3u | "
                "person %.2f  no person %.2f  %s\n",
                invoke_ms, (unsigned)brightness, person, no_person,
                person > no_person ? "<- PERSON" : "");
}
