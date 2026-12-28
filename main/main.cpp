// ======================================================================
// Live digit recognition on ESP32-S3 with a WEB PAGE (version 6)
//
//  camera -> centre square (ROI) -> grayscale -> rotate -> digit_preproc.h
//         -> 28x28 -> INT8 CNN (TFLite Micro) -> digit 0..9
//
//  The board makes its own Wi-Fi hotspot (no internet / router needed):
//     Wi-Fi name : ESP32-DIGIT      password : 12345678
//     open in a browser :  http://192.168.4.1
//  The page shows the live camera view with the ROI box, the 28x28 image the
//  model really sees, the prediction, and buttons to rotate/mirror/flip.
// ======================================================================
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "esp_camera.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "img_converters.h"
#include "nvs_flash.h"
#include "sdkconfig.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

#ifndef TFLITE_SCHEMA_VERSION
#define TFLITE_SCHEMA_VERSION (3)
#endif

#include "digit_preproc.h"
#include "test_samples.h"  // 10 MNIST images + PC answers (start-up self-test)
#include "ui_helpers.h"

extern const unsigned char g_model_data[];
extern const unsigned int g_model_data_len;

// ============================ SETTINGS ================================
#define ARENA_IN_PSRAM 0
static constexpr size_t kArenaSize = 60 * 1024;
static constexpr uint32_t kTaskStackBytes = 16 * 1024;

// Camera pins (typical for this kind of ESP32-S3 CAM board; verify on yours)
static constexpr int kPinXclk = 15, kPinSda = 4, kPinScl = 5;
static constexpr int kPinD0 = 11, kPinD1 = 9, kPinD2 = 8, kPinD3 = 10;
static constexpr int kPinD4 = 12, kPinD5 = 18, kPinD6 = 17, kPinD7 = 16;
static constexpr int kPinVsync = 6, kPinHref = 7, kPinPclk = 13;

// Start-up values. You can change all of them LIVE from the web page;
// when you find good values, copy them here so they survive a reboot.
static constexpr int kDefaultRoi = 160;      // side of the green box in camera pixels (96..192)
static constexpr int kDefaultRot = 0;        // turn the box content: 0, 1=90, 2=180, 3=270 degrees clockwise
static constexpr int kDefaultHMirror = 1;    // mirror the camera left-right (0/1)
static constexpr int kDefaultVFlip = 0;      // flip the camera up-down (0/1)
static constexpr int kDefaultDilate = 2;     // pen thickness level (0..4); ballpoint 2-3, marker 0-1
static constexpr int kDefaultInkDark = 1;    // 1 = dark ink on light paper
static constexpr int kDefaultMinContrast = 40;  // paper-vs-ink contrast needed (20..90); lower = accepts fainter ink
static constexpr int kDefaultFast = 0;       // 1 = half-resolution preprocessing (about 4x faster, a bit less detail)
static constexpr float kSmoothAlpha = 0.5f;  // answer smoothing: 1.0 = no smoothing, 0.3 = very smooth
static constexpr int kMissReset = 3;         // forget the smoothing after this many frames without a digit
static constexpr int kRoiMin = 96, kRoiMax = 192;
static constexpr bool kRgb565ByteSwap = false;  // true if the camera picture looks like random noise
// Where the 3 image work buffers live. PSRAM = always fits (Wi-Fi uses much internal RAM).
// true = PSRAM (safe, a bit slower), false = internal RAM (faster, needs ~110 KB free).
static constexpr bool kWorkBuffersInPsram = true;

// Wi-Fi hotspot made by the board
static const char* const kApSsid = "ESP32-DIGIT";
static const char* const kApPass = "12345678";  // at least 8 characters

static constexpr int kSerialPrintEveryMs = 1000;
static constexpr int kJpegEveryMs = 300;   // how often the page's camera picture is refreshed
static constexpr int kWarmupFrames = 5;
// ======================================================================

// ---------- shared between the camera loop and the web server ----------
struct Cfg {
    volatile int roi, rot, hm, vf, dil, dark, minc, fast;
    volatile int sensor_dirty;
};
static Cfg g_cfg = {kDefaultRoi, kDefaultRot, kDefaultHMirror, kDefaultVFlip, kDefaultDilate, kDefaultInkDark,
                    kDefaultMinContrast, kDefaultFast, 1};
static SemaphoreHandle_t g_mu = nullptr;  // protects g_state and g_jpg
static ui::State g_state;
static uint8_t* g_jpg = nullptr;
static size_t g_jpg_len = 0;
static volatile int g_ui_ms = -100000;    // last time the web page asked for something

static int now_ms() { return (int)(esp_timer_get_time() / 1000); }

// ------------------------------ web page ------------------------------
static const char kPage[] = R"HTML(<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-S3 Digit Camera</title>
<style>
body{font-family:Arial,sans-serif;background:#10141a;color:#e8eef5;margin:10px}
h2{margin:4px 0 10px}
.row{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start}
.card{background:#1b222c;border-radius:10px;padding:10px}
#wrap{position:relative;width:min(92vw,480px)}
#cam{width:100%;display:block;background:#000;border-radius:6px;min-height:120px}
#box{position:absolute;border:3px solid #22e06b;box-sizing:border-box;pointer-events:none}
#c28{width:224px;height:224px;image-rendering:pixelated;background:#000;border:1px solid #555}
#pred{font-size:88px;font-weight:bold;line-height:1}
.bar{display:flex;align-items:center;gap:6px;font-size:13px;margin:1px 0}
.bar span{width:14px}
.bar div{height:10px;background:#3b82f6;border-radius:3px}
button{background:#2b3a4d;color:#fff;border:0;border-radius:6px;padding:9px 12px;margin:3px;font-size:15px}
.small{font-size:13px;color:#9fb0c3}
table{border-collapse:collapse;margin-top:6px}
td{border:1px solid #3a4658;padding:2px 7px;text-align:center}
</style></head><body>
<h2>ESP32-S3 live digit recognition</h2>
<div class="row">
 <div class="card"><div class="small">Camera view. The green box is the area the model sees.</div>
  <div id="wrap"><img id="cam" alt="camera"><div id="box"></div></div></div>
 <div class="card"><div class="small">Model input (28x28)</div>
  <canvas id="c28" width="28" height="28"></canvas><div class="small" id="ink"></div></div>
 <div class="card"><div class="small">Prediction (smoothed over several frames)</div><div id="pred">-</div>
  <div id="conf" class="small"></div><div id="bars"></div><div id="info" class="small"></div></div>
</div>
<div class="card" style="margin-top:12px">
 <div class="small">Controls (they apply immediately)</div>
 <button onclick="act('rot',(S.rot+1)%4)">Rotate 90&deg;</button>
 <button onclick="act('hm',1-S.hm)">Mirror left-right</button>
 <button onclick="act('vf',1-S.vf)">Flip up-down</button>
 <button onclick="act('dark',1-S.dark)">Ink dark/light</button><br>
 <button onclick="act('dil',Math.max(0,S.dil-1))">Thinner pen -</button>
 <button onclick="act('dil',Math.min(4,S.dil+1))">Thicker pen +</button>
 <button onclick="act('roi',Math.max(96,S.roi-16))">Box smaller</button>
 <button onclick="act('roi',Math.min(192,S.roi+16))">Box bigger</button><br>
 <button onclick="act('minc',Math.max(20,S.minc-10))">Accept fainter ink</button>
 <button onclick="act('minc',Math.min(90,S.minc+10))">Reject fainter ink</button>
 <button id="fastbtn" onclick="act('fast',1-S.fast)">Speed: normal</button>
 <button id="fz" onclick="frozen=!frozen;this.textContent=frozen?'Resume':'Freeze result'">Freeze result</button>
 <div class="small" id="set"></div>
</div>
<div class="card" style="margin-top:12px">
 <div class="small">Save the 28x28 image you see as a labeled sample (press the TRUE digit). "none" = something that is not a digit.
 Samples stay in this browser; download them to train later.</div>
 <div id="lab"></div>
 <button onclick="dl()">Download samples</button><button onclick="clr()">Clear samples</button>
 <div class="small" id="dsmsg"></div><div class="small" id="dswarn"></div>
 <table id="dst" class="small"></table>
</div>
<script>
var S={rot:0,hm:0,vf:0,dil:2,dark:1,roi:160,fw:320,fh:240,minc:60,fast:0};
var frozen=false,last=null,DS=[];
try{DS=JSON.parse(localStorage.getItem('ds')||'[]');}catch(e){DS=[];}
function $(i){return document.getElementById(i);}
function act(k,v){fetch('/set?'+k+'='+v).then(function(){setTimeout(poll,60);}).catch(function(){});}
function drawBox(){
  var b=$('box');
  b.style.left=((S.fw-S.roi)/2/S.fw*100)+'%';
  b.style.top=((S.fh-S.roi)/2/S.fh*100)+'%';
  b.style.width=(S.roi/S.fw*100)+'%';
  b.style.height=(S.roi/S.fh*100)+'%';
}
function draw28(d){
  var c=$('c28'),x=c.getContext('2d'),im=x.createImageData(28,28);
  for(var i=0;i<784;i++){var v=d[i];im.data[4*i]=v;im.data[4*i+1]=v;im.data[4*i+2]=v;im.data[4*i+3]=255;}
  x.putImageData(im,0,0);
}
function mkLab(){
  var h='';
  for(var k=0;k<10;k++){h+='<button onclick="save('+k+')">'+k+'</button>';}
  h+='<button onclick="save(10)">none</button>';
  $('lab').innerHTML=h;
}
function persist(){
  try{localStorage.setItem('ds',JSON.stringify(DS));$('dswarn').textContent='';}
  catch(e){$('dswarn').textContent='Browser storage is full: download the samples, then clear them.';}
}
function save(l){
  if(!last||!last.ok){$('dswarn').textContent='Nothing to save: no digit-like shape is being detected right now.';return;}
  DS.push({l:l,p:last.pred,c:last.conf,d:last.d28});
  persist();renderDs();
}
function renderDs(){
  var n=[],ok=[],i;
  for(i=0;i<11;i++){n.push(0);ok.push(0);}
  for(i=0;i<DS.length;i++){var s=DS[i];n[s.l]++;if(s.l<10&&s.p===s.l){ok[s.l]++;}}
  var tn=0,tok=0;
  for(i=0;i<10;i++){tn+=n[i];tok+=ok[i];}
  var h='<tr><td>label</td>';
  for(i=0;i<11;i++){h+='<td>'+(i<10?i:'none')+'</td>';}
  h+='</tr><tr><td>saved</td>';
  for(i=0;i<11;i++){h+='<td>'+n[i]+'</td>';}
  h+='</tr><tr><td>model right</td>';
  for(i=0;i<10;i++){h+='<td>'+ok[i]+'</td>';}
  h+='<td>-</td></tr>';
  $('dst').innerHTML=h;
  $('dsmsg').textContent=DS.length+' samples saved. Digit accuracy so far: '+(tn?Math.round(100*tok/tn)+'% ('+tok+' of '+tn+')':'-')+
    (n[10]?'. Non-digit samples saved: '+n[10]+' (the model cannot say "none" yet)':'');
}
function dl(){
  var o={version:1,note:'28x28 uint8 images made by the ESP32 pipeline. l=label (10=none), p=model prediction, c=confidence',samples:DS};
  var b=new Blob([JSON.stringify(o)],{type:'application/json'});
  var a=document.createElement('a');
  a.href=URL.createObjectURL(b);a.download='digit_samples_'+DS.length+'.json';
  document.body.appendChild(a);a.click();document.body.removeChild(a);
}
function clr(){if(confirm('Delete all saved samples?')){DS=[];persist();renderDs();}}
function poll(){
  fetch('/state').then(function(r){return r.json();}).then(function(s){
    S.rot=s.rot;S.hm=s.hm;S.vf=s.vf;S.dil=s.dil;S.dark=s.dark;S.roi=s.roi;S.fw=s.fw;S.fh=s.fh;S.minc=s.minc;S.fast=s.fast;
    drawBox();
    $('fastbtn').textContent='Speed: '+(s.fast?'fast (half resolution)':'normal');
    $('set').textContent='rotate='+(s.rot*90)+' deg, mirror='+s.hm+', flip='+s.vf+', pen level='+s.dil+', box='+s.roi+' px, ink='+(s.dark?'dark':'light')+', min contrast='+s.minc+', speed='+(s.fast?'fast':'normal');
    if(frozen)return;
    last=s;
    draw28(s.d28);
    if(s.ok){
      $('pred').textContent=s.pred;
      $('pred').style.opacity=(s.stable>=3?1:0.45);
      $('conf').textContent='confidence '+s.conf+'% | same answer for '+s.stable+' frame(s)'+(s.stable>=3?'':' (settling...)');
      $('ink').textContent='ink level '+s.ink+'/1000 (MNIST is about 131), digit box '+s.bw+'x'+s.bh+' px';
    }else{
      $('pred').textContent='-';
      $('pred').style.opacity=1;
      $('conf').textContent='no digit: '+s.reason;
      $('ink').textContent='';
    }
    var h='';
    for(var k=0;k<10;k++){h+='<div class="bar"><span>'+k+'</span><div style="width:'+(s.probs[k]*1.6)+'px"></div>'+s.probs[k]+'%</div>';}
    $('bars').innerHTML=h;
    $('info').textContent='speed '+s.fps+' fps | wait '+s.cap+' ms, preprocess '+s.pre+' ms, inference '+s.inf+' ms';
  }).catch(function(){});
}
function img(){
  var n=new Image();
  n.onload=function(){$('cam').src=n.src;setTimeout(img,150);};
  n.onerror=function(){setTimeout(img,600);};
  n.src='/frame.jpg?'+Date.now();
}
mkLab();renderDs();
setInterval(poll,400);poll();img();
</script></body></html>)HTML";

static esp_err_t h_root(httpd_req_t* req) {
    g_ui_ms = now_ms();
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, kPage, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t h_state(httpd_req_t* req) {
    g_ui_ms = now_ms();
    static ui::State snap;
    static char json[4608];
    xSemaphoreTake(g_mu, portMAX_DELAY);
    snap = g_state;
    xSemaphoreGive(g_mu);
    snap.roi = g_cfg.roi; snap.rot = g_cfg.rot; snap.hm = g_cfg.hm;
    snap.vf = g_cfg.vf; snap.dil = g_cfg.dil; snap.dark = g_cfg.dark;
    snap.minc = g_cfg.minc; snap.fast = g_cfg.fast;
    const int n = ui::build_state_json(json, sizeof(json), snap);
    if (n < 0) return httpd_resp_send_500(req);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_send(req, json, n);
}

static esp_err_t h_frame(httpd_req_t* req) {
    g_ui_ms = now_ms();
    uint8_t* copy = nullptr;
    size_t len = 0;
    xSemaphoreTake(g_mu, portMAX_DELAY);
    if (g_jpg != nullptr && g_jpg_len > 0) {
        copy = (uint8_t*)malloc(g_jpg_len);
        if (copy != nullptr) { memcpy(copy, g_jpg, g_jpg_len); len = g_jpg_len; }
    }
    xSemaphoreGive(g_mu);
    if (copy == nullptr) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "no frame yet");
    }
    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    const esp_err_t e = httpd_resp_send(req, (const char*)copy, len);
    free(copy);
    return e;
}

static esp_err_t h_set(httpd_req_t* req) {
    g_ui_ms = now_ms();
    char q[96], v[12];
    if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) {
        if (httpd_query_key_value(q, "rot", v, sizeof(v)) == ESP_OK) g_cfg.rot = ui::clampi(atoi(v), 0, 3);
        if (httpd_query_key_value(q, "hm", v, sizeof(v)) == ESP_OK) { g_cfg.hm = atoi(v) ? 1 : 0; g_cfg.sensor_dirty = 1; }
        if (httpd_query_key_value(q, "vf", v, sizeof(v)) == ESP_OK) { g_cfg.vf = atoi(v) ? 1 : 0; g_cfg.sensor_dirty = 1; }
        if (httpd_query_key_value(q, "dil", v, sizeof(v)) == ESP_OK) g_cfg.dil = ui::clampi(atoi(v), 0, 4);
        if (httpd_query_key_value(q, "roi", v, sizeof(v)) == ESP_OK) g_cfg.roi = ui::clampi(atoi(v), kRoiMin, kRoiMax);
        if (httpd_query_key_value(q, "dark", v, sizeof(v)) == ESP_OK) g_cfg.dark = atoi(v) ? 1 : 0;
        if (httpd_query_key_value(q, "minc", v, sizeof(v)) == ESP_OK) g_cfg.minc = ui::clampi(atoi(v), 20, 90);
        if (httpd_query_key_value(q, "fast", v, sizeof(v)) == ESP_OK) g_cfg.fast = atoi(v) ? 1 : 0;
    }
    httpd_resp_set_type(req, "text/plain");
    return httpd_resp_sendstr(req, "ok");
}

static esp_err_t h_favicon(httpd_req_t* req) {
    httpd_resp_set_status(req, "204 No Content");
    return httpd_resp_send(req, nullptr, 0);
}

static void wifi_init_softap() {
    esp_err_t r = nvs_flash_init();
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    esp_netif_init();
    esp_event_loop_create_default();
    esp_netif_create_default_wifi_ap();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_wifi_init(&cfg);
    wifi_config_t wc;
    memset(&wc, 0, sizeof(wc));
    strncpy((char*)wc.ap.ssid, kApSsid, sizeof(wc.ap.ssid) - 1);
    wc.ap.ssid_len = (uint8_t)strlen(kApSsid);
    strncpy((char*)wc.ap.password, kApPass, sizeof(wc.ap.password) - 1);
    wc.ap.channel = 1;
    wc.ap.max_connection = 2;
    wc.ap.authmode = WIFI_AUTH_WPA2_PSK;
    esp_wifi_set_mode(WIFI_MODE_AP);
    esp_wifi_set_config(WIFI_IF_AP, &wc);
    esp_wifi_start();
}

static void reg(httpd_handle_t srv, const char* uri, esp_err_t (*fn)(httpd_req_t*)) {
    httpd_uri_t u;
    memset(&u, 0, sizeof(u));
    u.uri = uri;
    u.method = HTTP_GET;
    u.handler = fn;
    httpd_register_uri_handler(srv, &u);
}

static void start_ui() {
    wifi_init_softap();
    httpd_config_t hc = HTTPD_DEFAULT_CONFIG();
    hc.stack_size = 8192;
    hc.max_uri_handlers = 8;
    httpd_handle_t srv = nullptr;
    if (httpd_start(&srv, &hc) != ESP_OK) {
        printf("ERROR: web server did not start\n");
        return;
    }
    reg(srv, "/", h_root);
    reg(srv, "/state", h_state);
    reg(srv, "/frame.jpg", h_frame);
    reg(srv, "/set", h_set);
    reg(srv, "/favicon.ico", h_favicon);
    printf("\n*** WEB PAGE READY ***\n");
    printf("1) Connect your phone/laptop to Wi-Fi  \"%s\"  (password \"%s\")\n", kApSsid, kApPass);
    printf("2) Open a browser at   http://192.168.4.1\n");
    printf("   (the phone may say 'no internet'; stay connected, that is normal)\n\n");
}

// ------------------------------ camera -------------------------------
static inline uint8_t rgb565_to_gray(const uint8_t* p) {
    uint8_t hb = p[0], lb = p[1];
    if (kRgb565ByteSwap) { const uint8_t t = hb; hb = lb; lb = t; }
    const int r = hb & 0xF8;
    const int g = ((hb & 0x07) << 5) | ((lb & 0xE0) >> 3);
    const int b = (lb & 0x1F) << 3;
    return (uint8_t)((r * 77 + g * 150 + b * 29) >> 8);
}

static void roi_to_gray(const camera_fb_t* fb, int rx, int ry, int rs, uint8_t* gray) {
    for (int y = 0; y < rs; ++y) {
        const uint8_t* p = fb->buf + ((size_t)(ry + y) * fb->width + rx) * 2;
        uint8_t* o = gray + y * rs;
        for (int x = 0; x < rs; ++x) o[x] = rgb565_to_gray(p + 2 * x);
    }
}

static bool init_camera() {
    camera_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.pin_pwdn = -1;
    cfg.pin_reset = -1;
    cfg.pin_xclk = kPinXclk;
    cfg.pin_sccb_sda = kPinSda;
    cfg.pin_sccb_scl = kPinScl;
    cfg.pin_d0 = kPinD0; cfg.pin_d1 = kPinD1; cfg.pin_d2 = kPinD2; cfg.pin_d3 = kPinD3;
    cfg.pin_d4 = kPinD4; cfg.pin_d5 = kPinD5; cfg.pin_d6 = kPinD6; cfg.pin_d7 = kPinD7;
    cfg.pin_vsync = kPinVsync;
    cfg.pin_href = kPinHref;
    cfg.pin_pclk = kPinPclk;
    cfg.xclk_freq_hz = 20000000;
    cfg.ledc_timer = LEDC_TIMER_0;
    cfg.ledc_channel = LEDC_CHANNEL_0;
    cfg.pixel_format = PIXFORMAT_RGB565;
    cfg.frame_size = FRAMESIZE_QVGA;
    cfg.jpeg_quality = 12;
    cfg.fb_count = 2;
    cfg.fb_location = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode = CAMERA_GRAB_LATEST;
    const esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) {
        printf("ERROR: camera init failed: 0x%x (%s)\n", (unsigned)err, esp_err_to_name(err));
        return false;
    }
    sensor_t* s = esp_camera_sensor_get();
    if (s != nullptr) printf("Camera sensor PID     : 0x%04x (OV3660 should be 0x3660)\n", (unsigned)s->id.PID);
    return true;
}

static void apply_sensor_flags() {
    sensor_t* s = esp_camera_sensor_get();
    if (s == nullptr) return;
    s->set_hmirror(s, g_cfg.hm);
    s->set_vflip(s, g_cfg.vf);
}

// ------------------------------- model -------------------------------
static void load_image(TfLiteTensor* input, const unsigned char* img) {
    const float inv = 1.0f / (255.0f * input->params.scale);
    const int zp = input->params.zero_point;
    for (int p = 0; p < 784; ++p) {
        int q = (int)lroundf((float)img[p] * inv) + zp;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        input->data.int8[p] = (int8_t)q;
    }
}

static int argmax10(const int8_t* v) {
    int best = 0;
    for (int k = 1; k < 10; ++k) if (v[k] > v[best]) best = k;
    return best;
}

static int pct_of(const TfLiteTensor* out, int q) {
    const int p = (int)lroundf(((float)q - (float)out->params.zero_point) * out->params.scale * 100.0f);
    return ui::clampi(p, 0, 100);
}

static void set_reason_only(const char* why) {
    xSemaphoreTake(g_mu, portMAX_DELAY);
    g_state.ok = 0;
    g_state.pred = -1;
    strncpy(g_state.reason, why, sizeof(g_state.reason) - 1);
    g_state.reason[sizeof(g_state.reason) - 1] = '\0';
    xSemaphoreGive(g_mu);
}

static void live_task(void* arg) {
    (void)arg;
    g_mu = xSemaphoreCreateMutex();
    printf("\n===== Live digit recognition v5: ESP32-S3 camera + TFLite Micro + web page =====\n");
    printf("Free internal heap    : %u bytes\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    printf("Free PSRAM            : %u bytes\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    // ---------- model ----------
    const tflite::Model* model = tflite::GetModel(g_model_data);
    static tflite::MicroMutableOpResolver<5> resolver;
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddMean();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    const uint32_t caps = ARENA_IN_PSRAM ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
                                         : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint8_t* arena = (uint8_t*)heap_caps_aligned_alloc(16, kArenaSize, caps);
    if (arena == nullptr) { printf("ERROR: arena allocation failed\n"); vTaskDelete(nullptr); return; }
    static tflite::MicroInterpreter interpreter(model, resolver, arena, kArenaSize);
    if (interpreter.AllocateTensors() != kTfLiteOk) { printf("ERROR: AllocateTensors failed\n"); vTaskDelete(nullptr); return; }
    TfLiteTensor* input = interpreter.input(0);
    TfLiteTensor* output = interpreter.output(0);
    printf("Arena given / used    : %u / %u bytes\n", (unsigned)kArenaSize, (unsigned)interpreter.arena_used_bytes());

    int same = 0, worst = 0;
    for (int i = 0; i < NUM_TEST_SAMPLES; ++i) {
        load_image(input, test_images[i]);
        interpreter.Invoke();
        const int8_t* o = output->data.int8;
        if (argmax10(o) == pc_int8_pred[i]) ++same;
        for (int k = 0; k < 10; ++k) {
            const int d = abs((int)o[k] - (int)pc_int8_output[i][k]);
            if (d > worst) worst = d;
        }
    }
    printf("Self-test (stored MNIST): %d / %d same as PC, max output diff %d\n", same, NUM_TEST_SAMPLES, worst);

    // ---------- web page ----------
    start_ui();
    printf("Free internal heap now: %u bytes (after Wi-Fi + web server)\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    // ---------- camera ----------
    if (!init_camera()) {
        set_reason_only("camera init failed (see Monitor)");
        while (true) vTaskDelay(pdMS_TO_TICKS(1000));
    }
    for (int i = 0; i < kWarmupFrames; ++i) {
        camera_fb_t* w = esp_camera_fb_get();
        if (w) esp_camera_fb_return(w);
    }

    const size_t buf_bytes = (size_t)kRoiMax * kRoiMax;
    const uint32_t bcaps = kWorkBuffersInPsram ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
                                               : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint8_t* gray = (uint8_t*)heap_caps_malloc(buf_bytes, bcaps);
    uint8_t* work = (uint8_t*)heap_caps_malloc(buf_bytes, bcaps);
    uint8_t* tmp = (uint8_t*)heap_caps_malloc(buf_bytes, bcaps);
    if (!gray || !work || !tmp) {
        printf("ERROR: work buffer allocation failed (3 x %u bytes, in %s). Free internal %u, free PSRAM %u\n",
               (unsigned)buf_bytes, kWorkBuffersInPsram ? "PSRAM" : "internal RAM",
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
        set_reason_only("buffer allocation failed");
        while (true) vTaskDelay(pdMS_TO_TICKS(1000));
    }
    printf("Work buffers          : 3 x %u bytes in %s\n", (unsigned)buf_bytes, kWorkBuffersInPsram ? "PSRAM" : "internal RAM");
    printf("Free internal heap    : %u bytes (camera running)\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    uint8_t out28[784];

    printf("Ready. Open the web page and hold ONE dark digit on white paper under the camera.\n\n");

    int last_print = -100000, last_jpeg = -100000;
    int frames = 0, fps = 0, fps_t0 = now_ms();

    while (true) {
        if (g_cfg.sensor_dirty) { apply_sensor_flags(); g_cfg.sensor_dirty = 0; }
        const int roi = ui::clampi(g_cfg.roi, kRoiMin, kRoiMax);
        const int rot = g_cfg.rot, dil = g_cfg.dil;
        const bool dark = g_cfg.dark != 0;
        const int minc = ui::clampi(g_cfg.minc, 20, 90);
        const bool fast = g_cfg.fast != 0;

        const int64_t t0 = esp_timer_get_time();
        camera_fb_t* fb = esp_camera_fb_get();
        if (fb == nullptr) { printf("WARN: no camera frame\n"); vTaskDelay(pdMS_TO_TICKS(200)); continue; }
        const int64_t t1 = esp_timer_get_time();
        if (fb->format != PIXFORMAT_RGB565 || (int)fb->width < roi || (int)fb->height < roi) {
            printf("ERROR: unexpected frame (%d x %d, format %d)\n", (int)fb->width, (int)fb->height, (int)fb->format);
            esp_camera_fb_return(fb);
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        const int fw = (int)fb->width, fh = (int)fb->height;
        const int rx = (fw - roi) / 2, ry = (fh - roi) / 2;
        roi_to_gray(fb, rx, ry, roi, gray);

        // picture for the web page (only while someone is watching)
        const int now = now_ms();
        if (now - g_ui_ms < 4000 && now - last_jpeg >= kJpegEveryMs) {
            uint8_t* jb = nullptr;
            size_t jl = 0;
            static bool warned = false;
            if (!(frame2jpg(fb, 50, &jb, &jl) && jb != nullptr)) {
                if (!warned) { printf("WARN: JPEG encoding failed (low internal RAM?) free internal %u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL)); warned = true; }
            } else {
                xSemaphoreTake(g_mu, portMAX_DELAY);
                if (g_jpg != nullptr) free(g_jpg);
                g_jpg = jb;
                g_jpg_len = jl;
                xSemaphoreGive(g_mu);
            }
            last_jpeg = now_ms();
        }
        esp_camera_fb_return(fb);
        const int64_t t2 = esp_timer_get_time();

        ui::rotate_inplace(gray, roi, rot);
        int psize = roi, dil_eff = dil;
        if (fast) {  // half resolution: about 4x less work, strokes are half as thick, so use one dilation less
            ui::downscale2x_inplace(gray, roi);
            psize = roi / 2;
            dil_eff = dil > 0 ? dil - 1 : 0;
        }
        digit::Result pr;
        const bool ok = digit::preprocess(gray, psize, work, tmp, out28, dark, dil_eff, minc, &pr);
        if (fast) { pr.bbox_w *= 2; pr.bbox_h *= 2; }
        const int64_t t3 = esp_timer_get_time();

        ++frames;
        if (now_ms() - fps_t0 >= 1000) { fps = frames * 1000 / (now_ms() - fps_t0); frames = 0; fps_t0 = now_ms(); }

        int best = -1, conf = 0, second = -1, conf2 = 0, probs[10] = {0};
        int inf_ms = 0;
        static float sm[10];
        static bool have_sm = false;
        static int miss = 0, stable = 0, last_best = -1;
        if (ok) {
            load_image(input, out28);
            const int64_t ta = esp_timer_get_time();
            interpreter.Invoke();
            inf_ms = (int)((esp_timer_get_time() - ta) / 1000);
            const int8_t* o = output->data.int8;
            miss = 0;
            for (int k = 0; k < 10; ++k) {
                const float p = (float)pct_of(output, o[k]) / 100.0f;
                sm[k] = have_sm ? (kSmoothAlpha * p + (1.0f - kSmoothAlpha) * sm[k]) : p;
            }
            have_sm = true;
            best = 0;
            for (int k = 1; k < 10; ++k) if (sm[k] > sm[best]) best = k;
            second = (best == 0) ? 1 : 0;
            for (int k = 0; k < 10; ++k) {
                probs[k] = (int)lroundf(sm[k] * 100.0f);
                if (k != best && sm[k] > sm[second]) second = k;
            }
            conf = probs[best];
            conf2 = probs[second];
            stable = (best == last_best) ? stable + 1 : 1;
            last_best = best;
        } else if (++miss >= kMissReset) {
            have_sm = false;
            stable = 0;
            last_best = -1;
        }

        // publish to the web page
        xSemaphoreTake(g_mu, portMAX_DELAY);
        g_state.ok = ok ? 1 : 0;
        strncpy(g_state.reason, ok ? "" : pr.reason, sizeof(g_state.reason) - 1);
        g_state.reason[sizeof(g_state.reason) - 1] = '\0';
        g_state.pred = best;
        g_state.conf = conf;
        for (int k = 0; k < 10; ++k) g_state.probs[k] = probs[k];
        long ink_sum = 0;
        for (int i = 0; i < 784; ++i) { g_state.d28[i] = ok ? out28[i] : 0; ink_sum += ok ? out28[i] : 0; }
        g_state.ink = (int)(ink_sum * 1000 / (784 * 255));
        g_state.bw = pr.bbox_w;
        g_state.bh = pr.bbox_h;
        g_state.fps = fps;
        g_state.cap_ms = (int)((t1 - t0) / 1000);
        g_state.pre_ms = (int)((t3 - t2) / 1000);
        g_state.inf_ms = inf_ms;
        g_state.fw = fw;
        g_state.fh = fh;
        g_state.stable = ok ? stable : 0;
        xSemaphoreGive(g_mu);

        if (now_ms() - last_print >= kSerialPrintEveryMs) {
            if (ok) {
                printf(">>> PREDICTION: %d (%d%%, stable %d)  2nd: %d (%d%%) | digit box %dx%d | ink %d/1000 | preprocess %d ms, inference %d ms | %d fps\n",
                       best, conf, stable, second, conf2, pr.bbox_w, pr.bbox_h, g_state.ink, (int)((t3 - t2) / 1000), inf_ms, fps);
            } else {
                printf("no digit: %s | %d fps\n", pr.reason, fps);
            }
            last_print = now_ms();
        }
        vTaskDelay(1);
    }
}

extern "C" void app_main(void) {
    xTaskCreate(live_task, "live", kTaskStackBytes, nullptr, 5, nullptr);
}
