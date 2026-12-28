# CMakeLists.txt of the "main" folder (NOT the one in the project root)
idf_component_register(
    SRCS "main.cpp" "model_data.cc"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_timer esp_psram esp_wifi esp_netif esp_event nvs_flash esp_http_server)
